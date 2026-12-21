#include "mlir/Transforms/DialectConversion.h"
#include "shortnail/Conversion/Passes.h"
#include "shortnail/Dialect/CoreDSL/CoreDSLOps.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/HWArith/HWArithOps.h"

namespace mlir {
namespace shortnail {
#define GEN_PASS_DEF_COREDSLEXPLODESTRUCTREGISTERS
#include "shortnail/Conversion/Passes.h.inc"
} // namespace shortnail
} // namespace mlir

using namespace mlir;
using namespace mlir::shortnail;
using namespace circt;

// prefix to prepend to the exploded state elements
// an index will be appended to the prefix to avoid name conflicts
#define PREFIX "EXPLODED"

namespace {

// The callbacks are called with a string that consists of the register name,
// concatenated with the member names, so we can either explode the register,
// or reference the already exploded registers by name
template <typename ScalarValueAction, typename StructMemberEntryAction,
          typename StructMemberExitAction>
void traverseStructReg(std::string &regName, hw::StructType type,
                       ScalarValueAction scalarValueAction,
                       StructMemberEntryAction structMemberEntryAction,
                       StructMemberExitAction structMemberExitAction) {
  const size_t regNameSize = regName.size();
  for (hw::StructType::FieldInfo fieldInfo : type.getElements()) {
    regName += "_";
    regName += fieldInfo.name.getValue();
    if (auto structType = llvm::dyn_cast<hw::StructType>(fieldInfo.type)) {
      structMemberEntryAction(structType, fieldInfo.name);
      traverseStructReg(regName, structType, scalarValueAction,
                        structMemberEntryAction, structMemberExitAction);
      structMemberExitAction(structType, fieldInfo.name);
    } else {
      scalarValueAction(regName, fieldInfo.name,
                        llvm::cast<IntegerType>(fieldInfo.type));
    }
    // Reset the string for the next iteration
    regName.resize(regNameSize);
  }
}

static constexpr auto emptyStructMemberEntryExitAction = [](hw::StructType,
                                                            StringAttr) {};

template <typename ScalarValueAction,
          typename StructMemberEntryAction =
              decltype(emptyStructMemberEntryExitAction),
          typename StructMemberExitAction =
              decltype(emptyStructMemberEntryExitAction)>
void traverseStructReg(StringRef regName, hw::StructType type,
                       ScalarValueAction scalarValueAction,
                       StructMemberEntryAction structMemberEntryAction =
                           emptyStructMemberEntryExitAction,
                       StructMemberExitAction structMemberExitAction =
                           emptyStructMemberEntryExitAction) {
  auto nameString = std::string(regName);
  return traverseStructReg(nameString, type, scalarValueAction,
                           structMemberEntryAction, structMemberExitAction);
}

// Everything the get / set rewrites need to know about an exploded register or
// alias, as the original op no longer exists at that point
struct ExplodedState {
  hw::StructType type;
  unsigned maxIndexWidth;
  // Symbols of the scalar replacements, in the order of traverseStructReg
  SmallVector<StringAttr> fieldSymbols;
};
using ExplodedStateMap = llvm::StringMap<ExplodedState>;

// Replaces all struct registers, and the aliases that reference them, by one
// scalar register / alias per struct member
static void explodeStateElements(coredsl::ISAXOp isax,
                                 ExplodedStateMap &explodedStates) {
  // Different members may be flattened to the same name, e.g. `a.b` and `a_b`,
  // and other symbols may already use the name. Hence, every new symbol gets
  // its own index.
  unsigned symbolCtr = 0;
  auto getUniqueSymbol = [&](StringRef name) {
    StringAttr symbol;
    do {
      symbol = StringAttr::get(isax.getContext(),
                               Twine(PREFIX) + Twine(symbolCtr++) + "_" + name);
    } while (SymbolTable::lookupSymbolIn(isax, symbol));
    return symbol;
  };

  for (auto reg :
       llvm::make_early_inc_range(isax.getOps<coredsl::RegisterOp>())) {
    auto structType = dyn_cast<hw::StructType>(reg.getRegType());
    if (!structType) {
      continue;
    }
    ExplodedState state{structType, reg.getMaxIndexWidth(), {}};
    OpBuilder b(reg);
    traverseStructReg(
        reg.getSymName(), structType,
        [&](StringRef newRegName, StringAttr, IntegerType fieldType) {
          StringAttr symbol = getUniqueSymbol(newRegName);
          auto newReg = coredsl::RegisterOp::create(
              b, reg.getLoc(), {}, symbol, reg.getIsConst(),
              reg.getIsVolatile(), reg.getNumElementsAttr(), {}, fieldType,
              reg.getAccessMode());
          newReg->setDiscardableAttrs(reg->getDiscardableAttrDictionary());
          state.fieldSymbols.push_back(symbol);
        });
    explodedStates.try_emplace(reg.getSymName(), std::move(state));
  }

  // The struct registers must still exist here to query the alias properties
  for (auto alias :
       llvm::make_early_inc_range(isax.getOps<coredsl::AliasOp>())) {
    auto found = explodedStates.find(alias.getRef());
    if (found == explodedStates.end()) {
      continue;
    }
    ExplodedState state{
        found->second.type, alias.getMemInfo()->maxIdxWidth, {}};
    OpBuilder b(alias);
    size_t fieldIdx = 0;
    traverseStructReg(
        alias.getSymName(), state.type,
        [&](StringRef newAliasName, StringAttr, IntegerType) {
          StringAttr symbol = getUniqueSymbol(newAliasName);
          auto newAlias = coredsl::AliasOp::create(
              b, alias.getLoc(), symbol,
              FlatSymbolRefAttr::get(found->second.fieldSymbols[fieldIdx++]),
              alias.getIsConstAttr(), alias.getIsVolatileAttr(),
              alias.getFromAttr(), alias.getToAttr());
          newAlias->setDiscardableAttrs(alias->getDiscardableAttrDictionary());
          state.fieldSymbols.push_back(symbol);
        });
    explodedStates.try_emplace(alias.getSymName(), std::move(state));
    alias.erase();
  }

  for (auto reg :
       llvm::make_early_inc_range(isax.getOps<coredsl::RegisterOp>())) {
    if (explodedStates.contains(reg.getSymName())) {
      reg.erase();
    }
  }
}

static IntegerType getMinIntegerType(MLIRContext *ctx, int64_t value) {
  auto signedness = IntegerType::Unsigned;
  // llvm::bit_width is for unsigned integers only, so check how many bits
  // are necessary for the positive value and then add one for the sign bit
  if (value < 0) {
    value = -value;
    signedness = IntegerType::Signed;
  }
  int bitWidth = llvm::bit_width(static_cast<uint64_t>(value)) +
                 (signedness == IntegerType::Signed);
  bitWidth = std::max(1, bitWidth);
  return IntegerType::get(ctx, bitWidth, signedness);
}

// Emits add of base to offset, truncating to maxIndexWidth if the result type
// is larger
static Value emitTruncatedOffset(ConversionPatternRewriter &rewriter,
                                 MLIRContext *ctx, Value base, int64_t offset,
                                 unsigned maxIndexWidth, Location loc) {
  if (offset == 0 && base != nullptr) {
    // We don't need to insert a cast here, because if base is larger than
    // maxIndexWidth, the original op was not valid in the first place
    return base;
  }
  const auto offsetType = getMinIntegerType(ctx, offset);
  const auto offsetAttr = IntegerAttr::get(offsetType, offset);
  auto offsetConstant = hwarith::ConstantOp::create(
      rewriter, loc, offsetAttr.getType(), offsetAttr);
  Operation *index = offsetConstant;
  if (base != nullptr) {
    index = hwarith::AddOp::create(rewriter, loc, {base, offsetConstant});
  }
  auto indexType = index->getResult(0).getType();
  const unsigned indexWidth = indexType.getIntOrFloatBitWidth();
  const unsigned neededWidth = std::min(indexWidth, maxIndexWidth);
  if (indexWidth > neededWidth || indexType.isSignedInteger()) {
    auto idxType = IntegerType::get(ctx, neededWidth, IntegerType::Unsigned);
    return hwarith::CastOp::create(rewriter, loc, idxType, index->getResult(0));
  }
  return index->getResult(0);
}

static Value concatenateValues(ConversionPatternRewriter &rewriter,
                               Location loc, const SmallVector<Value> &vals) {
  Value currentValue = vals[0];
  for (size_t i = 1, end = vals.size(); i < end; ++i) {
    currentValue =
        coredsl::ConcatOp::create(rewriter, loc, currentValue, vals[i]);
  }
  return currentValue;
}

struct StructRewriteSetOps : public OpConversionPattern<coredsl::SetOp> {
  const ExplodedStateMap &explodedStates;

  StructRewriteSetOps(MLIRContext *ctx, const ExplodedStateMap &explodedStates)
      : OpConversionPattern<coredsl::SetOp>(ctx),
        explodedStates{explodedStates} {}

  LogicalResult
  matchAndRewrite(coredsl::SetOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ctx = getContext();
    auto base = op.getBase();
    auto from = op.getFromAttr();
    auto to = op.getToAttr();
    auto loc = op.getLoc();
    // Check if the symbol is one of the removed ones
    StringRef symbolName = op.getSym();
    auto found = explodedStates.find(symbolName);
    if (found != explodedStates.end()) {
      auto structType = found->second.type;
      ArrayRef<StringAttr> fieldSymbols = found->second.fieldSymbols;
      if (to != nullptr) {
        // Handle ranged access: Because the input value is an integer of size
        // range-size * struct-size, we need to extract the relevant values
        // manually and assign them to the right scalar register
        auto value = op.getValue();
        auto idxType = IndexType::get(ctx);
        const size_t numElements = std::abs(to.getInt() - from.getInt()) + 1;
        size_t currBitPos = numElements * *structType.getBitWidth();
        const unsigned maxIndexWidth = found->second.maxIndexWidth;
        const int64_t step = from.getInt() <= to.getInt() ? 1 : -1;
        const int64_t end = to.getInt() + step;
        for (int64_t i = from.getInt(); i != end; i += step) {
          auto idxVal =
              emitTruncatedOffset(rewriter, ctx, base, i, maxIndexWidth, loc);
          size_t fieldIdx = 0;
          traverseStructReg(
              symbolName, structType,
              [&rewriter, &fieldSymbols, &fieldIdx, &currBitPos, &loc, &value,
               &idxVal, idxType,
               ctx](StringRef, StringAttr fieldName, IntegerType type) {
                currBitPos -= type.getWidth();
                const size_t bitsBegin = currBitPos;
                const size_t bitsEnd = currBitPos + type.getWidth() - 1;
                const auto bitsBeginAttr = IntegerAttr::get(idxType, bitsBegin);
                const auto bitsEndAttr = IntegerAttr::get(idxType, bitsEnd);
                assert(!type.isSignless());
                IntegerType bitExtractResType =
                    type.isSigned() ? IntegerType::get(ctx, type.getWidth(),
                                                       IntegerType::Unsigned)
                                    : type;
                auto extractedBits = coredsl::BitExtractOp::create(
                    rewriter, loc, bitExtractResType, nullptr, bitsEndAttr,
                    bitsBeginAttr, value);
                Value valueToWrite = extractedBits->getResult(0);
                if (bitExtractResType != type) {
                  valueToWrite = coredsl::CastOp::create(rewriter, loc, type,
                                                         valueToWrite);
                }
                coredsl::SetOp::create(rewriter, loc, idxVal, nullptr, nullptr,
                                       fieldSymbols[fieldIdx++], valueToWrite);
              });
        }
      } else {
        // Single element access: Extract the struct members and set the
        // exploded scalar registers
        SmallVector<Value> valueStack{op.getValue()};
        size_t fieldIdx = 0;
        traverseStructReg(
            symbolName, structType,
            [&rewriter, &fieldSymbols, &fieldIdx, &valueStack, &loc, &base,
             &from, &to](StringRef, StringAttr fieldName, IntegerType type) {
              auto writtenValue = valueStack.back();
              auto extractOp = hw::StructExtractOp::create(
                  rewriter, loc, writtenValue, fieldName);
              coredsl::SetOp::create(rewriter, loc, base, from, to,
                                     fieldSymbols[fieldIdx++],
                                     extractOp->getResult(0));
            },
            [&rewriter, &valueStack, &loc](hw::StructType type,
                                           StringAttr fieldName) {
              auto toExtractFrom = valueStack.back();
              Value structVal = toExtractFrom;
              assert(llvm::isa<hw::StructType>(structVal.getType()));
              auto extractOp = hw::StructExtractOp::create(
                  rewriter, loc, toExtractFrom, fieldName);
              valueStack.push_back(extractOp);
            },
            [&valueStack](hw::StructType, StringAttr) {
              valueStack.pop_back();
            });
      }
      rewriter.eraseOp(op);
      return LogicalResult::success();
    }
    return LogicalResult::failure();
  }
};

struct StructRewriteGetOps : public OpConversionPattern<coredsl::GetOp> {
  const ExplodedStateMap &explodedStates;

  StructRewriteGetOps(MLIRContext *ctx, const ExplodedStateMap &explodedStates)
      : OpConversionPattern<coredsl::GetOp>(ctx),
        explodedStates{explodedStates} {}

  LogicalResult
  matchAndRewrite(coredsl::GetOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = getContext();
    auto type = op.getResult().getType();
    // Check if sym is one of the exploded structs
    auto found = explodedStates.find(op.getSym());
    if (found != explodedStates.end()) {
      auto structType = found->second.type;
      ArrayRef<StringAttr> fieldSymbols = found->second.fieldSymbols;
      StringRef symbolName = op.getSym();

      auto base = op.getBase();
      auto from = op.getFromAttr();
      auto to = op.getToAttr();
      auto loc = op.getLoc();
      Value replacement = nullptr;
      if (to != nullptr) {
        // Ranged access: Because the return value is a scalar value in this
        // case, read all scalar values from the exploded registers and
        // concatenate them using comb.concat
        assert(from);
        SmallVector<Value> toConcatenate;
        const unsigned maxIndexWidth = found->second.maxIndexWidth;
        const int64_t step = from.getInt() <= to.getInt() ? 1 : -1;
        const int64_t end = to.getInt() + step;
        for (int64_t i = from.getInt(); i != end; i += step) {
          auto newBase =
              emitTruncatedOffset(rewriter, ctx, base, i, maxIndexWidth, loc);
          size_t fieldIdx = 0;
          traverseStructReg(symbolName, structType,
                            [&rewriter, &fieldSymbols, &fieldIdx, &loc,
                             &newBase,
                             &toConcatenate](StringRef, StringAttr fieldName,
                                             IntegerType type) {
                              auto gotValue = coredsl::GetOp::create(
                                  rewriter, loc, type, newBase, nullptr,
                                  nullptr, fieldSymbols[fieldIdx++]);
                              toConcatenate.push_back(gotValue);
                            });
        }
        replacement = concatenateValues(rewriter, loc, toConcatenate);
      } else {
        // Single element access: Read the scalar values and bundle them into a
        // struct
        SmallVector<Value> structMembers;
        // Stores the indices in structMembers from which a nested struct's
        // members begin, so they can be bundled into an intermediate struct
        SmallVector<size_t> structBeginIndices = {};
        size_t fieldIdx = 0;
        traverseStructReg(
            symbolName, structType,
            [&rewriter, &fieldSymbols, &fieldIdx, &loc, &structMembers, &base,
             &from, &to](StringRef, StringAttr fieldName, IntegerType type) {
              auto gotValue =
                  coredsl::GetOp::create(rewriter, loc, type, base, from, to,
                                         fieldSymbols[fieldIdx++]);
              structMembers.push_back(gotValue.getResult());
            },
            [&structBeginIndices, &structMembers](hw::StructType, StringAttr) {
              structBeginIndices.push_back(structMembers.size());
            },
            [&rewriter, &loc, &structBeginIndices,
             &structMembers](hw::StructType type, StringAttr fieldName) {
              const size_t structBeginIdx = structBeginIndices.back();
              auto currStructMembers = ArrayRef(
                  structMembers.begin() + structBeginIdx, structMembers.end());
              auto structVal = hw::StructCreateOp::create(rewriter, loc, type,
                                                          currStructMembers);
              structMembers.resize(structBeginIdx);
              structBeginIndices.pop_back();
              structMembers.push_back(structVal.getResult());
            });
        auto finalStruct =
            hw::StructCreateOp::create(rewriter, loc, type, structMembers);
        replacement = finalStruct.getResult();
      }
      rewriter.replaceOp(op, replacement);
      return LogicalResult::success();
    }
    return LogicalResult::failure();
  }
};

struct CoreDSLExplodeStructRegisters
    : public mlir::shortnail::impl::CoreDSLExplodeStructRegistersBase<
          CoreDSLExplodeStructRegisters> {
  using CoreDSLExplodeStructRegistersBase::CoreDSLExplodeStructRegistersBase;

  void runOnOperation() override {
    coredsl::ISAXOp isax = getOperation();
    auto &ctx = getContext();
    ExplodedStateMap explodedStates;
    explodeStateElements(isax, explodedStates);

    ConversionTarget target{ctx};
    target.addLegalDialect<hwarith::HWArithDialect, comb::CombDialect,
                           hw::HWDialect, coredsl::CoreDSLDialect>();
    target.addDynamicallyLegalOp<coredsl::GetOp>(
        [&explodedStates](coredsl::GetOp op) {
          return !explodedStates.contains(op.getSym());
        });
    target.addDynamicallyLegalOp<coredsl::SetOp>(
        [&explodedStates](coredsl::SetOp op) {
          return !explodedStates.contains(op.getSym());
        });
    RewritePatternSet patterns{&ctx};
    patterns.insert<StructRewriteGetOps, StructRewriteSetOps>(&ctx,
                                                              explodedStates);

    if (failed(applyPartialConversion(isax, target, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
