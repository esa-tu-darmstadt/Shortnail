#include "StructUtils.h"

#include "shortnail/Conversion/Passes.h"
#include "shortnail/Dialect/CoreDSL/CoreDSLOps.h"

#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HWArith/HWArithOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir {
namespace shortnail {
#define GEN_PASS_DEF_COREDSLEXPLODESTRUCTVALUES
#include "shortnail/Conversion/Passes.h.inc"
} // namespace shortnail
} // namespace mlir

using namespace mlir;
using namespace mlir::shortnail;
using namespace circt;

namespace {

// Converts every (nested) struct to its scalar members
struct StructTypeConverter : public TypeConverter {
  StructTypeConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](hw::StructType type, SmallVectorImpl<Type> &results) {
      flattenStructType(type, results);
      return success();
    });
    // Operations that this pass does not convert keep using structs
    addSourceMaterialization([](OpBuilder &b, hw::StructType type,
                                ValueRange inputs, Location loc) -> Value {
      // The inputs may already be bundled by another materialization
      return buildStruct(b, loc, type, flattenStructs(b, inputs, loc));
    });
    addTargetMaterialization(
        [](OpBuilder &b, TypeRange, ValueRange inputs, Location loc) {
          return flattenStructs(b, inputs, loc);
        });
  }

private:
  static SmallVector<Value> flattenStructs(OpBuilder &b, ValueRange values,
                                           Location loc) {
    SmallVector<Value> scalars;
    for (Value value : values) {
      flattenStruct(b, loc, value, scalars);
    }
    return scalars;
  }
};

} // namespace

static SmallVector<Value> flattenValues(ArrayRef<ValueRange> values) {
  SmallVector<Value> result;
  for (ValueRange range : values) {
    llvm::append_range(result, range);
  }
  return result;
}

// Divides the scalars of flattened values into one range per original type
static SmallVector<ValueRange> splitScalars(ValueRange scalars,
                                            TypeRange types) {
  SmallVector<ValueRange> result;
  for (Type type : types) {
    SmallVector<Type> scalarTypes;
    flattenStructType(type, scalarTypes);
    result.push_back(scalars.take_front(scalarTypes.size()));
    scalars = scalars.drop_front(scalarTypes.size());
  }
  assert(scalars.empty() && "more scalars than expected by the types");
  return result;
}

// Divides the scalars of a flattened struct into one range per member
static SmallVector<ValueRange> splitMembers(ValueRange scalars,
                                            hw::StructType type) {
  SmallVector<Type> memberTypes;
  type.getInnerTypes(memberTypes);
  return splitScalars(scalars, memberTypes);
}

// Converts the attributes of arguments or results. The attributes of a struct
// apply to all of its scalars.
static ArrayAttr convertAttrs(ArrayAttr attrs, TypeRange types) {
  if (!attrs) {
    return attrs;
  }
  SmallVector<Attribute> newAttrs;
  for (auto [attr, type] : llvm::zip_equal(attrs, types)) {
    SmallVector<Type> scalars;
    flattenStructType(type, scalars);
    newAttrs.append(scalars.size(), attr);
  }
  return ArrayAttr::get(attrs.getContext(), newAttrs);
}

// Returns whether a constant of the type can be divided by flattenConstant
static bool isSupportedConstantType(Type type) {
  if (auto structType = dyn_cast<hw::StructType>(type)) {
    return llvm::all_of(structType.getElements(), [](const auto &member) {
      return isSupportedConstantType(member.type);
    });
  }
  return isa<IntegerType, hw::ArrayType, hw::UnpackedArrayType>(type);
}

// Creates one constant per scalar
static void flattenConstant(OpBuilder &b, Location loc, Attribute value,
                            Type type, SmallVectorImpl<Value> &scalars) {
  if (auto structType = dyn_cast<hw::StructType>(type)) {
    for (auto [member, memberValue] :
         llvm::zip_equal(structType.getElements(), cast<ArrayAttr>(value))) {
      flattenConstant(b, loc, memberValue, member.type, scalars);
    }
    return;
  }
  if (auto intType = dyn_cast<IntegerType>(type)) {
    // The signedness of the attribute may differ from the member type
    auto intAttr =
        IntegerAttr::get(intType, cast<IntegerAttr>(value).getValue());
    if (!intType.isSignless()) {
      scalars.push_back(hwarith::ConstantOp::create(b, loc, intType, intAttr));
      return;
    }
    value = intAttr;
  }
  Operation *constant = hw::materializeConstant(b, value, type, loc);
  assert(constant && "unsupported constant type");
  scalars.push_back(constant->getResult(0));
}

// The struct operations also accept type aliases of structs, which are not
// converted
static LogicalResult rejectTypeAliases(Operation *op) {
  auto isAlias = [](Type type) { return isa<hw::TypeAliasType>(type); };
  if (llvm::any_of(op->getOperandTypes(), isAlias) ||
      llvm::any_of(op->getResultTypes(), isAlias)) {
    return op->emitError("type aliases of structs are not supported");
  }
  return success();
}

namespace {

struct AggregateConstantPattern
    : public OpConversionPattern<hw::AggregateConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::AggregateConstantOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Patterns must not fail after modifying the IR
    if (!isSupportedConstantType(op.getType())) {
      op.emitError("constant structs only support members that are integers, "
                   "arrays or other structs");
      return failure();
    }
    SmallVector<Value> scalars;
    flattenConstant(rewriter, op.getLoc(), op.getFields(), op.getType(),
                    scalars);
    rewriter.replaceOpWithMultiple(op, {scalars});
    return success();
  }
};

struct StructCreatePattern : public OpConversionPattern<hw::StructCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructCreateOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(rejectTypeAliases(op))) {
      return failure();
    }
    SmallVector<Value> scalars = flattenValues(adaptor.getInput());
    rewriter.replaceOpWithMultiple(op, {scalars});
    return success();
  }
};

struct StructExtractPattern : public OpConversionPattern<hw::StructExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructExtractOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(rejectTypeAliases(op))) {
      return failure();
    }
    rewriter.replaceOpWithMultiple(
        op, {splitMembers(adaptor.getInput(),
                          op.getInput().getType())[op.getFieldIndex()]});
    return success();
  }
};

struct StructExplodePattern : public OpConversionPattern<hw::StructExplodeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructExplodeOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(rejectTypeAliases(op))) {
      return failure();
    }
    rewriter.replaceOpWithMultiple(
        op, splitScalars(adaptor.getInput(), op.getResultTypes()));
    return success();
  }
};

struct StructInjectPattern : public OpConversionPattern<hw::StructInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::StructInjectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(rejectTypeAliases(op))) {
      return failure();
    }
    SmallVector<ValueRange> members =
        splitMembers(adaptor.getInput(), op.getInput().getType());
    members[op.getFieldIndex()] = adaptor.getNewValue();
    SmallVector<Value> scalars = flattenValues(members);
    rewriter.replaceOpWithMultiple(op, {scalars});
    return success();
  }
};

struct SelectPattern : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value condition = llvm::getSingleElement(adaptor.getCondition());
    SmallVector<Value> scalars;
    for (auto [trueValue, falseValue] :
         llvm::zip_equal(adaptor.getTrueValue(), adaptor.getFalseValue())) {
      auto newOp = arith::SelectOp::create(rewriter, op.getLoc(), condition,
                                           trueValue, falseValue);
      newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      scalars.push_back(newOp);
    }
    rewriter.replaceOpWithMultiple(op, {scalars});
    return success();
  }
};

// Converts the types of all operands, results and block arguments. Unlike the
// upstream patterns for scf and func operations, it keeps all attributes and
// supports scf.execute_region, which Treenail generates around every cf.switch.
// Must not be used for operations with operand segments, because their sizes
// are copied unchanged.
struct ConvertTypesPattern : public ConversionPattern {
  ConvertTypesPattern(const TypeConverter &converter, StringRef opName,
                      MLIRContext *ctx)
      : ConversionPattern(converter, opName, /*benefit=*/1, ctx) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      ArrayAttr argAttrs = call.getArgAttrsAttr();
      ArrayAttr resAttrs = call.getResAttrsAttr();
      if ((argAttrs && argAttrs.size() != op->getNumOperands()) ||
          (resAttrs && resAttrs.size() != op->getNumResults())) {
        return rewriter.notifyMatchFailure(
            op, "number of argument or result attributes does not match");
      }
    }

    OperationState state(op->getLoc(), op->getName());
    state.addOperands(flattenValues(operands));
    state.addAttributes(op->getAttrs());

    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                state.types))) {
      return failure();
    }

    for (Region &region : op->getRegions()) {
      if (failed(rewriter.convertRegionTypes(&region, *getTypeConverter()))) {
        return failure();
      }
      Region *newRegion = state.addRegion();
      rewriter.inlineRegionBefore(region, *newRegion, newRegion->end());
    }

    Operation *newOp = rewriter.create(state);
    if (auto call = dyn_cast<func::CallOp>(newOp)) {
      call.setArgAttrsAttr(
          convertAttrs(call.getArgAttrsAttr(), op->getOperandTypes()));
      call.setResAttrsAttr(
          convertAttrs(call.getResAttrsAttr(), op->getResultTypes()));
    }

    rewriter.replaceOpWithMultiple(
        op, splitScalars(newOp->getResults(), op->getResultTypes()));
    return success();
  }
};

// Unlike the upstream pattern, this one converts the attributes of arguments
// and results
struct FuncPattern : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FunctionType type = op.getFunctionType();
    SmallVector<Type> inputs, results;
    if (failed(getTypeConverter()->convertTypes(type.getInputs(), inputs)) ||
        failed(getTypeConverter()->convertTypes(type.getResults(), results)) ||
        failed(
            rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter()))) {
      return failure();
    }
    rewriter.modifyOpInPlace(op, [&]() {
      op.setFunctionType(rewriter.getFunctionType(inputs, results));
      op.setArgAttrsAttr(convertAttrs(op.getArgAttrsAttr(), type.getInputs()));
      op.setResAttrsAttr(convertAttrs(op.getResAttrsAttr(), type.getResults()));
    });
    return success();
  }
};

// The upstream pattern only supports 1:1 conversions and drops attributes
struct SwitchPattern : public OpConversionPattern<cf::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::SwitchOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Successors may occur multiple times, and converting a block replaces it.
    // Hence, look up each successor again.
    for (unsigned i = 0, end = op->getNumSuccessors(); i < end; ++i) {
      Block *block = op->getSuccessor(i);
      if (getTypeConverter()->isLegal(block->getArgumentTypes())) {
        continue;
      }
      auto conversion = getTypeConverter()->convertBlockSignature(block);
      if (!conversion) {
        return failure();
      }
      rewriter.applySignatureConversion(block, *conversion, getTypeConverter());
    }
    SmallVector<SmallVector<Value>> caseOperands;
    for (ArrayRef<ValueRange> operands : adaptor.getCaseOperands()) {
      caseOperands.push_back(flattenValues(operands));
    }
    auto newOp = cf::SwitchOp::create(
        rewriter, op.getLoc(), llvm::getSingleElement(adaptor.getFlag()),
        op.getDefaultDestination(), flattenValues(adaptor.getDefaultOperands()),
        op.getCaseValuesAttr(), op.getCaseDestinations(),
        llvm::to_vector_of<ValueRange>(caseOperands));
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct CoreDSLExplodeStructValues
    : public mlir::shortnail::impl::CoreDSLExplodeStructValuesBase<
          CoreDSLExplodeStructValues> {
  using CoreDSLExplodeStructValuesBase::CoreDSLExplodeStructValuesBase;

  // Converts all types used by the given operations with ConvertTypesPattern
  template <typename... Ops>
  static void addConvertTypes(const TypeConverter &converter,
                              RewritePatternSet &patterns,
                              ConversionTarget &target) {
    (patterns.add<ConvertTypesPattern>(converter, Ops::getOperationName(),
                                       patterns.getContext()),
     ...);
    target.addDynamicallyLegalOp<Ops...>(
        [&](Operation *op) { return converter.isLegal(op); });
  }

  void runOnOperation() override {
    MLIRContext &ctx = getContext();

    // The dialect conversion does not visit unreachable blocks, but they may
    // branch to blocks with converted arguments
    IRRewriter rewriter(&ctx);
    (void)eraseUnreachableBlocks(rewriter, getOperation()->getRegions());

    StructTypeConverter converter;
    RewritePatternSet patterns(&ctx);
    ConversionTarget target(ctx);
    // Other operations, e.g. accesses of struct registers, are not converted
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    patterns.add<AggregateConstantPattern, StructCreatePattern,
                 StructExtractPattern, StructExplodePattern,
                 StructInjectPattern, SelectPattern, FuncPattern>(converter,
                                                                  &ctx);
    // Must be preferred over the upstream pattern
    patterns.add<SwitchPattern>(converter, &ctx, /*benefit=*/2);
    target.addIllegalOp<hw::StructCreateOp, hw::StructExtractOp,
                        hw::StructExplodeOp, hw::StructInjectOp>();
    target.addDynamicallyLegalOp<hw::AggregateConstantOp, arith::SelectOp>(
        [&](Operation *op) { return converter.isLegal(op); });
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return converter.isSignatureLegal(op.getFunctionType());
    });

    addConvertTypes<scf::ConditionOp, scf::ExecuteRegionOp, scf::ForOp,
                    scf::IfOp, scf::IndexSwitchOp, scf::WhileOp, scf::YieldOp,
                    func::CallOp, func::ReturnOp>(converter, patterns, target);
    cf::populateCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);

    ConversionConfig config;
    // Folding constant structs creates hw.constant ops with non-signless types,
    // which are invalid: https://github.com/llvm/circt/issues/11309
    config.foldingMode = DialectConversionFoldingMode::Never;
    config.allowPatternRollback = false;
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

} // namespace
