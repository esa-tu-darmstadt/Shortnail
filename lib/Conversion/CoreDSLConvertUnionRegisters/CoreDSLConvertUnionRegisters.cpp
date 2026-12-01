#include "mlir/Transforms/DialectConversion.h"
#include "shortnail/Conversion/Passes.h"
#include "shortnail/Dialect/CoreDSL/CoreDSLOps.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/HWArith/HWArithOps.h"

namespace mlir {
namespace shortnail {
#define GEN_PASS_DEF_COREDSLCONVERTUNIONREGISTERS
#include "shortnail/Conversion/Passes.h.inc"
} // namespace shortnail
} // namespace mlir

using namespace mlir;
using namespace mlir::shortnail;
using namespace circt;

namespace {

// Examples:
// struct { i32 a, b } and struct {i16 x, y; i32 z}
// => { i16 x_a_upper, y_a_lower; i32 b_z }
// struct { i32 a, b } and i32 x
// => struct { i32 a_x, b }
// struct { i16 a, b, c } and i64 x
// => struct { i16 a_x, b_x, c_x, x_lower }

// IDEA: descend recursively into the smaller item
// struct { struct {i16 a, b}, i32 c } and i64 x
// => first descend into struct 1 then 2 to split up

// TODO: maybe avoid std::string allocation (maybe via Twine)
std::string appendBitRangeToName(hw::StructType::FieldInfo field, unsigned allocatedBits, unsigned bitsToAllocate) {
  // If we allocate the entire member, just use the name
  if (allocatedBits == 0 && bitsToAllocate == field.type.getIntOrFloatBitWidth()) {
    return field.name.str();
  }
  return field.name.str() + "_" + std::to_string(allocatedBits) + "_" + std::to_string(allocatedBits + bitsToAllocate);
}

// Recipe to rebuild the struct or union from the converted one
// TODO: also needs a set method or a separate struct to build the struct to set
class Recipe {
public:
  virtual ~Recipe() {}

  virtual Value applyRecipe(ConversionPatternRewriter &rewriter, Value toBuildFrom) const = 0;
};

class StructRecipe : public Recipe {
  hw::StructType targetType;

  SmallVector<std::unique_ptr<Recipe>> members;

public:
  StructRecipe(hw::StructType targetType, SmallVector<std::unique_ptr<Recipe>> members) : targetType{targetType}, members{std::move(members)} {}
  virtual ~StructRecipe() override = default;

  virtual Value applyRecipe(ConversionPatternRewriter &rewriter, Value toBuildFrom) const override {
    SmallVector<Value> structMembers;
    structMembers.reserve(members.size());
    for (const std::unique_ptr<Recipe> &member : members) {
      structMembers.push_back(member->applyRecipe(rewriter, toBuildFrom));
    }
    return hw::StructCreateOp::create(rewriter, toBuildFrom.getLoc(), targetType, structMembers);
  }
};

class UnionRecipe : public Recipe {
  hw::UnionType unionType;
  std::string unionMemberName;
  std::unique_ptr<Recipe> memberRecipe;

public:
  UnionRecipe(hw::UnionType unionType, std::string memberName, std::unique_ptr<Recipe> memberRecipe) : unionType{unionType}, unionMemberName{memberName}, memberRecipe{std::move(memberRecipe)} {}
  virtual ~UnionRecipe() override = default;

  virtual Value applyRecipe(ConversionPatternRewriter &rewriter, Value toBuildFrom) const override {
    Value v = memberRecipe->applyRecipe(rewriter, toBuildFrom);
    return hw::UnionCreateOp::create(rewriter, toBuildFrom.getLoc(), unionType, unionMemberName, v);
  }
};

class IntegerRecipe : public Recipe {
  IntegerType type;
  SmallVector<std::string> membersToGet;

public:
  IntegerRecipe(IntegerType type, SmallVector<std::string> members) : type{type}, membersToGet{std::move(members)} {}
  virtual ~IntegerRecipe() override = default;

  virtual Value applyRecipe(ConversionPatternRewriter &rewriter, Value toBuildFrom) const override {
    SmallVector<Value> members;
    members.reserve(membersToGet.size());
    for (const auto &memberName : membersToGet) {
      members.push_back(hw::StructExtractOp::create(rewriter, toBuildFrom.getLoc(), toBuildFrom, memberName));
    }
    Value result = members.front();
    for (size_t i = 1, end = members.size(); i != end; ++i) {
      result = coredsl::ConcatOp::create(rewriter, toBuildFrom.getLoc(), result, members[i]);
    }
    if (result.getType() != type) {
      assert(result.getType().getIntOrFloatBitWidth() == type.getWidth());
      result = coredsl::CastOp::create(rewriter, toBuildFrom.getLoc(), type, result);
    }
    return result;
  }
};

struct UnionRemovalInfo {
  SmallVector<hw::StructType::FieldInfo> combinedStructMembers;
  SmallVector<std::unique_ptr<Recipe>> largestMemberBuilder;
};

// TODO: this only needs to return the recipe for the largest union member
// TODO: better name
UnionRemovalInfo mergeSubsequentIntegerTypes(ArrayRef<ArrayRef<hw::StructType::FieldInfo>> types, size_t largestTypeIdx) {
  assert(types.size() > 1);
  SmallVector<hw::StructType::FieldInfo> result;
  // TODO: empty structs???
  auto *ctx = types[0][0].type.getContext();
  SmallVector<const hw::StructType::FieldInfo*> iterators;
  SmallVector<const hw::StructType::FieldInfo*> end_its;
  // For later rerbuildling the struct
  SmallVector<std::string> largestMemberCurrentElementMembers;
  SmallVector<std::unique_ptr<Recipe>> largestMemberRecipes;
  iterators.reserve(types.size());
  end_its.reserve(types.size());

  for (auto types : types) {
    iterators.push_back(types.begin());
    end_its.push_back(types.end());
  }
  // The bits that are already allocated for the member in iterators
  SmallVector<unsigned> allocatedBits(types.size(), 0);

  auto itAndEnd = llvm::zip_equal(iterators, end_its);
  auto itEndAllocated = llvm::zip_equal(iterators, end_its, allocatedBits);
  while (!std::all_of(itAndEnd.begin(), itAndEnd.end(), [](auto pair){
        auto [it, end] = pair;
        return it == end;
      })) {
    // Find the iterator whose member has the fewest bits left to allocate
    auto minIt = std::min_element(itEndAllocated.begin(), itEndAllocated.end(), [](auto item1, auto item2){
        auto [it1, end1, allocated1] = item1;
        auto [it2, end2, allocated2] = item2;
        // Make sure we always get a non-end iterator as a result
        if (it1 == end1) {
          return false;
        } else if (it2 == end2) {
          return true;
        }
        assert(allocated1 <= it1->type.getIntOrFloatBitWidth());
        assert(allocated2 <= it2->type.getIntOrFloatBitWidth());
        const unsigned remainingBits1 = it1->type.getIntOrFloatBitWidth() - allocated1;
        const unsigned remainingBits2 = it2->type.getIntOrFloatBitWidth() - allocated2;
        return remainingBits1 < remainingBits2;
    });
    assert(minIt != itEndAllocated.end());

    const unsigned bitsToAllocate = std::get<0>(*minIt)->type.getIntOrFloatBitWidth() - std::get<2>(*minIt);
    std::string memberName;

    for (size_t i = 0, end = iterators.size(); i != end; ++i) {
      auto &it = iterators[i];
      if (it == end_its[i]) {
        continue;
      }
      unsigned &allocated = allocatedBits[i];
      const unsigned newAllocated = allocated + bitsToAllocate;
      if (!memberName.empty()) {
        memberName += "__";
      }
      memberName += appendBitRangeToName(*it, allocated, bitsToAllocate);
      assert(newAllocated <= it->type.getIntOrFloatBitWidth());
      if (newAllocated == it->type.getIntOrFloatBitWidth()) {
        if (i == largestTypeIdx) {
          largestMemberRecipes.push_back(std::make_unique<IntegerRecipe>(cast<IntegerType>(it->type), std::move(largestMemberCurrentElementMembers)));
          largestMemberCurrentElementMembers = {};
        }
        allocated = 0;
        ++it;
      } else {
        if (i == largestTypeIdx) {
          largestMemberCurrentElementMembers.push_back(memberName);
        }
        allocated = newAllocated;
      }
    }
    result.push_back({StringAttr::get(ctx, memberName), IntegerType::get(ctx, bitsToAllocate, IntegerType::Unsigned)});
  }
  return UnionRemovalInfo{
    .combinedStructMembers = std::move(result),
    .largestMemberBuilder = std::move(largestMemberRecipes),
  };
}

// TODO: we don't need to always collect the recipe
hw::StructType convertUnionType(hw::UnionType type) {
  auto *ctx = type.getContext();
  // For non-struct union members, which also need field infos
  SmallVector<hw::StructType::FieldInfo> tmpFieldInfos;
  // Preallocate so references don't get invalidated. In the worst case, every
  // element is an integer
  tmpFieldInfos.reserve(type.getElements().size());
  SmallVector<ArrayRef<hw::StructType::FieldInfo>> fields;
  ArrayRef<hw::UnionType::FieldInfo> elements;
  size_t maxSizeIdx = 0;
  int64_t maxSize = 0;
  for (auto [idx, element] : llvm::enumerate(elements)) {
    if (auto structType = dyn_cast<hw::StructType>(element.type)) {
      // TODO: structs that contain structs still won't work here
      // Could flatten the structs, but need to record how to be able to rebuild
      // them then
      fields.push_back(structType.getElements());
    } else if (auto unionType = dyn_cast<hw::UnionType>(element.type)) {
      auto convertedUnion = convertUnionType(unionType);
      fields.push_back(convertedUnion.getElements());
    } else {
      auto intType = cast<IntegerType>(element.type);
      // TODO: there may be overlap with a name in a merged struct?
      tmpFieldInfos.push_back({element.name, intType});
      fields.push_back(tmpFieldInfos.back());
    }
    const int64_t typeSize = hw::getBitWidth(element.type);
    if (typeSize > maxSize) {
      maxSizeIdx = idx;
      maxSize = typeSize;
    }
  }
  auto [combinedMembers, structFields] = mergeSubsequentIntegerTypes(fields, maxSizeIdx);
  const auto &maxElement = elements[maxSizeIdx];
  std::unique_ptr<Recipe> memberRecipe;
  if (auto structType = dyn_cast<hw::StructType>(maxElement.type)) {
    memberRecipe = std::make_unique<StructRecipe>(structType, std::move(structFields));
  } else {
    assert(isa<IntegerType>(maxElement.type));
    assert(structFields.size() == 1);
    memberRecipe = std::move(structFields[0]);
  }
  auto unionRecipe = std::make_unique<UnionRecipe>(type, maxElement.name.str(), std::move(memberRecipe));
  // TDOO: return unionRecipe
  return hw::StructType::get(ctx, combinedMembers);
}

// NOTE: this is only top-level, so struct types nested within unions need to be
// handled separately
hw::StructType convertStructType(hw::StructType type) {
  SmallVector<hw::StructType::FieldInfo> fields;
  for (hw::StructType::FieldInfo field : type.getElements()) {
    Type type;
    if (auto structType = dyn_cast<hw::StructType>(field.type)) {
      type = convertStructType(structType);
    } else if (auto unionType = dyn_cast<hw::UnionType>(field.type)) { 
      type = convertUnionType(unionType);
    } else {
      type = field.type;
      // must be hwarith integer
      assert(isa<IntegerType>(type) && cast<IntegerType>(type).getSignedness() != IntegerType::Signless);
    }
    fields.push_back({field.name, type});
  }
  return hw::StructType::get(type.getContext(), fields);
}

struct UnionConversionPattern : public OpConversionPattern<coredsl::RegisterOp> {
  using OpConversionPattern<coredsl::RegisterOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(coredsl::RegisterOp op, OpAdaptor, ConversionPatternRewriter &rewriter) const override {
    if (auto unionType = dyn_cast<hw::UnionType>(op.getRegType())) {
      auto newType = convertUnionType(unionType);
      llvm::dbgs() << newType << "\n";
      // TODO:
    } else if (auto structType = dyn_cast<hw::StructType>(op.getRegType())) {
      auto newType = convertStructType(structType);
      if (newType == structType) {
        // TODO: is returning failure right here?
        return LogicalResult::failure();
      }
      // TODO: search for unions
    }
    return LogicalResult::failure();
  }
};

bool containsUnion(Type t) {
  if (auto structType = dyn_cast<hw::StructType>(t)) {
    for (auto element : structType.getElements()) {
      if (containsUnion(element.type)) {
        return true;
      }
    }
    return false;
  } else if (isa<hw::UnionType>(t)) {
    return true;
  } else {
    return false;
  }
}

struct CoreDSLConvertUnionRegisters
    : public mlir::shortnail::impl::CoreDSLConvertUnionRegistersBase<
          CoreDSLConvertUnionRegisters> {
  using CoreDSLConvertUnionRegistersBase::CoreDSLConvertUnionRegistersBase;

  void runOnOperation() override {
    // IDEA:
    // 1. Convert all union registers types
    // 2. Convert all reads or writes that now write the wrong type to first read the converted struct / union, then convert to the one we want
    coredsl::ISAXOp isax = getOperation();
    auto &ctx = getContext();
    RewritePatternSet patterns{&ctx};
    ConversionTarget target{ctx};
    target.addDynamicallyLegalOp<coredsl::RegisterOp>([](coredsl::RegisterOp op){
      return !containsUnion(op.getElementType());
    });
    patterns.insert<UnionConversionPattern>(&ctx);
    if (failed(applyPartialConversion(isax, target, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
