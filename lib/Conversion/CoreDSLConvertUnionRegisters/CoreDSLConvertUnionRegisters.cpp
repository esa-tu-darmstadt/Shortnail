//===- CoreDSLConvertUnionRegisters.cpp - remove union registers ----------===//
//
// This pass converts registers of union type, or of a struct type that contains
// a union to struct types by splitting up the members so each member can be
// rebuilt from the struct members.
// This is intended to be used in combination with the
// CoreDSLExplodeStructRegisters pass, which is why the splitting of members
// happens such that reading union members does not require reading the entire
// union
//
//===----------------------------------------------------------------------===//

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

using llvm::StringMap;

namespace {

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
  // The member this struct is derived from. Empty string if we do not need to derive it
  // Needed for nested structs / unions
  StringRef memberDerivedFrom;

public:
  StructRecipe(hw::StructType targetType, SmallVector<std::unique_ptr<Recipe>> members, StringRef memberDerivedFrom) : targetType{targetType}, members{std::move(members)}, memberDerivedFrom{memberDerivedFrom} {}
  virtual ~StructRecipe() override = default;

  virtual Value applyRecipe(ConversionPatternRewriter &rewriter, Value toBuildFrom) const override {
    SmallVector<Value> structMembers;
    structMembers.reserve(members.size());
    Value inputValue = toBuildFrom;
    if (!memberDerivedFrom.empty()) {
      inputValue = hw::StructExtractOp::create(rewriter, toBuildFrom.getLoc(), toBuildFrom, memberDerivedFrom);
    }
    for (const std::unique_ptr<Recipe> &member : members) {
      structMembers.push_back(member->applyRecipe(rewriter, inputValue));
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

// TODO: better name
UnionRemovalInfo mergeIntegerTypeRanges(ArrayRef<ArrayRef<hw::StructType::FieldInfo>> types, size_t largestTypeIdx) {
  assert(types.size() > 1);
  assert(largestTypeIdx < types.size());
  SmallVector<hw::StructType::FieldInfo> result;
  // TODO: empty structs???
  auto *ctx = types[0][0].type.getContext();
  SmallVector<const hw::StructType::FieldInfo*> iterators;
  SmallVector<const hw::StructType::FieldInfo*> end_its;
  // Record the members of the largest type so we can rebuild the union from it
  // This way all bits of the union will always be set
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
        const auto [it1, end1, allocated1] = item1;
        const auto [it2, end2, allocated2] = item2;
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
    std::string memberName = "";

    bool largestTypeOver = false;
    Type largestType;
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
          largestTypeOver = true;
          largestType = it->type;
        }
        allocated = 0;
        ++it;
      } else {
        allocated = newAllocated;
      }
    }
    largestMemberCurrentElementMembers.push_back(memberName);
    if (largestTypeOver) {
      largestMemberRecipes.push_back(std::make_unique<IntegerRecipe>(cast<IntegerType>(largestType), std::move(largestMemberCurrentElementMembers)));
      largestMemberCurrentElementMembers = {};
    }
    result.push_back({StringAttr::get(ctx, memberName), IntegerType::get(ctx, bitsToAllocate, IntegerType::Unsigned)});
  }
  return UnionRemovalInfo{
    .combinedStructMembers = std::move(result),
    .largestMemberBuilder = std::move(largestMemberRecipes),
  };
}

// TODO: Make this only convert the lowest level struct
// - This way we can iteratively apply the pattern until all unions are gone,
// without needing to implement complicated logic to convert nested unions
// - Especially the logic to convert the structs is exessively complicated
// if we try to do it in one go

bool isNested(hw::StructType type) {
  for (hw::StructType::FieldInfo field : type.getElements()) {
    if (!isa<IntegerType>(field.type)) {
      return true;
    }
  }
  return false;
}

std::pair<Type, std::unique_ptr<Recipe>> convertUnionType(hw::UnionType type, StringRef currentStructMember);

// Convert a struct that is nested within a union. This will convert any unions
// nested inside it and flatten any nested structs
std::pair<Type, std::unique_ptr<Recipe>> convertStructInUnion(hw::StructType type) {
  SmallVector<hw::StructType::FieldInfo> newFields;
  SmallVector<std::unique_ptr<Recipe>> memberRecipes;
  const auto elements = type.getElements();
  newFields.reserve(elements.size());
  memberRecipes.reserve(elements.size());
  for (hw::StructType::FieldInfo field : elements) {
    if (auto structType = dyn_cast<hw::StructType>(field.type)) {
      if (isNested(structType)) {
        auto [newType, recipe] = convertStructInUnion(structType);
        newFields.push_back(hw::StructType::FieldInfo{field.name, newType});
        memberRecipes.push_back(std::move(recipe));
        continue;
      }
      auto elements = structType.getElements();
      // TODO: the names of the structs may also be duplicates here
      newFields.insert(newFields.end(), elements.begin(), elements.end());
      // TODO: need to build a struct recipe for rebuilding the struct
      SmallVector<std::unique_ptr<Recipe>> structMemberRecipes;
      memberRecipes.reserve(elements.size());
      for (auto elem : elements) {
        auto recipe = std::make_unique<IntegerRecipe>(cast<IntegerType>(elem.type), SmallVector<std::string>{elem.name.str()});
        memberRecipes.push_back(std::move(recipe));
      }
      // TODO: do we need a member name here?
      memberRecipes.push_back(std::make_unique<StructRecipe>(structType, std::move(structMemberRecipes), ""));
    } else if (auto unionType = dyn_cast<hw::UnionType>(field.type)) {
      auto [newType, recipe] = convertUnionType(unionType, field.name);
      newFields.push_back(hw::StructType::FieldInfo{field.name, newType});
      memberRecipes.push_back(std::move(recipe));
    } else {
      assert(isa<IntegerType>(field.type));
      newFields.push_back(field);
      memberRecipes.push_back(std::make_unique<IntegerRecipe>(cast<IntegerType>(field.type), SmallVector<std::string>{field.name.str()}));
    }
  }
  auto *ctx = type.getContext();
  auto resultType = hw::StructType::get(ctx, newFields);
  // TODO: Not sure if we do need to give a member to read here
  auto recipe = std::make_unique<StructRecipe>(resultType, std::move(memberRecipes), "");
  return std::make_pair(resultType, std::move(recipe));
}

// TODO: we don't need to always collect the recipe
// If this is in the smaller part of the struct, we don't need a recipe
std::pair<Type, std::unique_ptr<Recipe>> convertUnionType(hw::UnionType type, StringRef currentStructMember) {
  auto *ctx = type.getContext();
  // For non-struct union members, which also need field infos
  SmallVector<hw::StructType::FieldInfo> tmpFieldInfos;
  // Preallocate so references don't get invalidated. In the worst case, every
  // element is an integer
  tmpFieldInfos.reserve(type.getElements().size());
  // For converting union to struct
  SmallVector<ArrayRef<hw::StructType::FieldInfo>> integerOnlyFields;
  ArrayRef<hw::UnionType::FieldInfo> elements = type.getElements();
  // For creating union with new members from this one
  SmallVector<hw::UnionType::FieldInfo> unionFieldInfo;
  unionFieldInfo.reserve(elements.size());
  size_t maxSizeIdx = 0;
  int64_t maxSize = 0;
  std::unique_ptr<Recipe> maxElementRecipe = nullptr;
  // NOTE: if this is true, we build a union with only the innermost members
  // converted
  bool haveNestedStructOrUnion = false;
  for (auto [idx, element] : llvm::enumerate(elements)) {
    // TODO: Maybe move maxTypeIdx check to the front and only generate recipe when this is the current max
    // - Would need to add an option to omit generating the recipe to convertUnionType
    std::unique_ptr<Recipe> currRecipe = nullptr;
    if (auto structType = dyn_cast<hw::StructType>(element.type)) {
      if (isNested(structType)) {
        auto [newType, recipe] = convertStructInUnion(structType);
        unionFieldInfo.push_back(hw::UnionType::FieldInfo{element.name, newType, element.offset});
        haveNestedStructOrUnion = true;
        currRecipe = std::move(recipe);
      } else {
        integerOnlyFields.push_back(structType.getElements());
        unionFieldInfo.push_back(element);
      }
    } else if (auto unionType = dyn_cast<hw::UnionType>(element.type)) {
      auto [convertedUnion, recipe] = convertUnionType(unionType, element.name);
      haveNestedStructOrUnion = true;
      unionFieldInfo.push_back(hw::UnionType::FieldInfo{element.name, convertedUnion, element.offset});
      currRecipe = std::move(recipe);
    } else {
      auto intType = cast<IntegerType>(element.type);
      // TODO: there may be overlap with a name in a merged struct?
      tmpFieldInfos.push_back({element.name, intType});
      integerOnlyFields.push_back(tmpFieldInfos.back());
      unionFieldInfo.push_back(element);
    }
    const int64_t typeSize = hw::getBitWidth(element.type);
    if (typeSize > maxSize) {
      maxSizeIdx = idx;
      maxSize = typeSize;
      maxElementRecipe = std::move(currRecipe);
    }
  }
  const auto &maxElement = elements[maxSizeIdx];
  if (haveNestedStructOrUnion) {
    auto newUnionType = hw::UnionType::get(ctx, unionFieldInfo);
    if (maxElementRecipe == nullptr) {
      // TODO: rebuild it!!!
      // THis means the recipe is a member that was not changed, so we can just build it based on the type
    }
    auto unionRecipe = std::make_unique<UnionRecipe>(type, maxElement.name.str(), std::move(maxElementRecipe));
    return std::make_pair(newUnionType, std::move(unionRecipe));
  }
  auto [combinedMembers, structFields] = mergeIntegerTypeRanges(integerOnlyFields, maxSizeIdx);
  std::unique_ptr<Recipe> memberRecipe;
  if (auto structType = dyn_cast<hw::StructType>(maxElement.type)) {
    memberRecipe = std::make_unique<StructRecipe>(structType, std::move(structFields), currentStructMember);
  } else {
    assert(isa<IntegerType>(maxElement.type));
    assert(structFields.size() == 1);
    memberRecipe = std::move(structFields[0]);
  }
  auto unionRecipe = std::make_unique<UnionRecipe>(type, maxElement.name.str(), std::move(memberRecipe));
  auto resultType = hw::StructType::get(ctx, combinedMembers);
  return std::make_pair(resultType, std::move(unionRecipe));
}

std::pair<hw::StructType, std::unique_ptr<Recipe>> convertStructType(hw::StructType type) {
  SmallVector<hw::StructType::FieldInfo> fields;
  SmallVector<std::unique_ptr<Recipe>> recipes;
  for (hw::StructType::FieldInfo field : type.getElements()) {
    Type type;
    std::unique_ptr<Recipe> recipe;
    if (auto structType = dyn_cast<hw::StructType>(field.type)) {
      // TODO: this might also need a member name
      auto [resultType, structRecipe] = convertStructType(structType);
      type = resultType;
      recipe = std::move(structRecipe);
    } else if (auto unionType = dyn_cast<hw::UnionType>(field.type)) {
      auto [resultType, unionRecipe] = convertUnionType(unionType, field.name);
      type = resultType;
      recipe = std::move(unionRecipe);
    } else {
      type = field.type;
      // must be hwarith integer
      assert(isa<IntegerType>(type) && cast<IntegerType>(type).getSignedness() != IntegerType::Signless);
      SmallVector<std::string> members = {field.name.str()};
      recipe = std::make_unique<IntegerRecipe>(cast<IntegerType>(type), std::move(members));
    }
    fields.push_back({field.name, type});
    recipes.push_back(std::move(recipe));
  }
  auto recipe = std::make_unique<StructRecipe>(type, std::move(recipes), "");
  return std::make_pair(hw::StructType::get(type.getContext(), fields), std::move(recipe));
}

// TODO: name
struct ConversionMapEntry {
  Type oldType, newType;
  std::unique_ptr<Recipe> recipe;
};

struct UnionConversionPattern : public OpConversionPattern<coredsl::RegisterOp> {
  using OpConversionPattern<coredsl::RegisterOp>::OpConversionPattern;

  StringMap<ConversionMapEntry> &registerNameToRecipe;
  StringMap<bool> &registerAlreadyVisited;

  UnionConversionPattern(MLIRContext *ctx, StringMap<ConversionMapEntry> &registerNameToRecipe, StringMap<bool> &registerAlreadyVisited) : OpConversionPattern<coredsl::RegisterOp>(ctx),  registerNameToRecipe{registerNameToRecipe}, registerAlreadyVisited{registerAlreadyVisited} {}

  LogicalResult matchAndRewrite(coredsl::RegisterOp op, OpAdaptor, ConversionPatternRewriter &rewriter) const override {
    assert(!registerAlreadyVisited[op.getSymName()] && "The register should not be visited twice in one run of the pattern");
    Type resultType;
    if (auto unionType = dyn_cast<hw::UnionType>(op.getRegType())) {
      auto [newType, recipe] = convertUnionType(unionType, "");
      registerNameToRecipe[op.getName()] = {
        .oldType = op.getElementType(),
        .newType = newType,
        .recipe = std::move(recipe),
      };
      resultType = newType;
    } else if (auto structType = dyn_cast<hw::StructType>(op.getRegType())) {
      auto [newType, recipe] = convertStructType(structType);
      if (newType == structType) {
        // TODO: is returning failure right here?
        return LogicalResult::failure();
      }
      resultType = newType;
      registerNameToRecipe[op.getName()] = {
        .oldType = op.getElementType(),
        .newType = newType,
        .recipe = std::move(recipe),
      };
    }
    registerAlreadyVisited[op.getName()] = true;
    auto newOp = coredsl::RegisterOp::create(rewriter, op.getLoc(), op.getName(), op.getIsConst(), op.getIsVolatile(), op.getNumElementsAttr(), nullptr, resultType, op.getAccessMode());
    rewriter.replaceOp(op, newOp);
    return LogicalResult::success();
  }
};

struct UnionRegisterGetConversion : public OpConversionPattern<coredsl::GetOp> {
  using OpConversionPattern<coredsl::GetOp>::OpConversionPattern;

  StringMap<ConversionMapEntry> &registerNameToRecipe;

  UnionRegisterGetConversion(MLIRContext *ctx, StringMap<ConversionMapEntry> &registerNameToRecipe) : OpConversionPattern<coredsl::GetOp>(ctx),  registerNameToRecipe{registerNameToRecipe} {}

  LogicalResult matchAndRewrite(coredsl::GetOp op, OpAdaptor, ConversionPatternRewriter &rewriter) const override {
    auto it = registerNameToRecipe.find(op.getSym());
    if (it == registerNameToRecipe.end()) {
      // TODO: is returning failure right here?
      return LogicalResult::failure();
    }
    auto &[oldType, newType, recipe] = it->getValue();
    auto newGet = coredsl::GetOp::create(rewriter, op.getLoc(), newType, op.getBase(), op.getFromAttr(), op.getToAttr(), op.getSym());
    auto replacingOp = recipe->applyRecipe(rewriter, newGet);
    rewriter.replaceOp(op, replacingOp);
    return LogicalResult::success();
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
    // IDEA for recursive usage:
    // - Iteratively convert structs
    // - Only convert the bottommost union in one step
    // - Problem: can't use a register containing a union as check for the legalizer
    //   - Does not fix nested structs in unions
    //     - Could do these iteratively too
    coredsl::ISAXOp isax = getOperation();
    auto &ctx = getContext();
    RewritePatternSet patterns{&ctx};
    ConversionTarget target{ctx};
    target.addLegalDialect<hw::HWDialect, coredsl::CoreDSLDialect>();
    StringMap<bool> registerAlreadyVisited;
    target.addDynamicallyLegalOp<coredsl::RegisterOp>([&registerAlreadyVisited](coredsl::RegisterOp op){
      // A register with a union is only illegal if we have not already done one conversion step
      if (containsUnion(op.getElementType())) {
        return registerAlreadyVisited[op.getSymName()];
      }
      return true;
    });
    StringMap<ConversionMapEntry> registerNameToRecipe;
    patterns.insert<UnionConversionPattern>(&ctx, registerNameToRecipe, registerAlreadyVisited);
    if (failed(applyPartialConversion(isax, target, std::move(patterns)))) {
      return signalPassFailure();
    }
    patterns.clear();
    target.addDynamicallyLegalOp<coredsl::GetOp>([&registerNameToRecipe](coredsl::GetOp op){
      auto it = registerNameToRecipe.find(op.getSym());
      if (it == registerNameToRecipe.end()) {
        return true;
      }
      // Because we are creating a register with the same name, we need to check
      // if this is an already converted op by checking its result type
      Type newType = it->getValue().newType;
      return op.getType() == newType;
    });
    patterns.insert<UnionRegisterGetConversion>(&ctx, registerNameToRecipe);
    if (failed(applyPartialConversion(isax, target, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
