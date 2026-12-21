//===- CoreDSLDialect.cpp - CoreDSL dialect -------------------------------===//
//
// Copyright 2021 Embedded Systems and Applications Group
//                Department of Computer Science
//                Technical University of Darmstadt, Germany
//
//===----------------------------------------------------------------------===//

#include "shortnail/Dialect/CoreDSL/CoreDSLDialect.h"
#include "shortnail/Dialect/CoreDSL/CoreDSLOps.h"

#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HWArith/HWArithDialect.h"
#include "circt/Dialect/HWArith/HWArithOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/InliningUtils.h"

using namespace mlir;
using namespace mlir::coredsl;
using namespace circt;

struct CoreDSLInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  //===--------------------------------------------------------------------===//
  // Analysis Hooks
  //
  // Unconditionally allow inlining, for now.
  //===--------------------------------------------------------------------===//

  virtual bool isLegalToInline(Operation *call, Operation *callable,
                               bool wouldBeCloned) const override {
    return true;
  }

  virtual bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                               IRMapping &valueMapping) const override {
    return true;
  }

  virtual bool isLegalToInline(Operation *op, Region *dest, bool wouldBeCloned,
                               IRMapping &valueMapping) const override {
    return true;
  }

  //===--------------------------------------------------------------------===//
  // Transformation Hooks
  //===--------------------------------------------------------------------===//

  /// Handle the given inlined terminator(std.return) by replacing it with a new
  /// operation as necessary.
  void handleTerminator(Operation *op, ValueRange valuesToRepl) const final {
    // Only "std.return" needs to be handled here.
    auto returnOp = cast<func::ReturnOp>(op);

    // Replace the values directly with the return operands.
    assert(returnOp.getNumOperands() == valuesToRepl.size());
    for (const auto &it : llvm::enumerate(returnOp.getOperands()))
      valuesToRepl[it.index()].replaceAllUsesWith(it.value());
  }

  /// Attempts to materialize a conversion for a type mismatch between a call
  /// from this dialect, and a callable region. This method should generate an
  /// operation that takes 'input' as the only operand, and produces a single
  /// result of 'resultType'. If a conversion can not be generated, nullptr
  /// should be returned.
  Operation *materializeCallConversion(OpBuilder &builder, Value input,
                                       Type resultType,
                                       Location conversionLoc) const final {
    return nullptr;
  }
};

//===----------------------------------------------------------------------===//
// CoreDSL dialect.
//===----------------------------------------------------------------------===//

void CoreDSLDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "shortnail/Dialect/CoreDSL/CoreDSL.cpp.inc"
      >();
  addInterfaces<CoreDSLInlinerInterface>();
}

namespace {

// This pattern is a workaround until https://github.com/llvm/circt/issues/11309
// is fixed
// Folding a hw.struct_extract or hw.struct_explode of a constant struct
// materializes hw.constant ops, even if the members have non-signless integer
// types, which hw.constant does not support
struct ConvertNonSignlessHWConstantToHWArith
    : public OpRewritePattern<hw::ConstantOp> {
  using OpRewritePattern<hw::ConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hw::ConstantOp op,
                                PatternRewriter &rewriter) const override {
    if (cast<IntegerType>(op.getType()).isSignless()) {
      return failure();
    }
    // Folding a hw.struct_explode creates multiple constants at once. Replace
    // all of them, as the IR must be valid after applying a pattern.
    for (auto constOp :
         llvm::make_early_inc_range(op->getBlock()->getOps<hw::ConstantOp>())) {
      auto type = cast<IntegerType>(constOp.getType());
      if (!type.isSignless()) {
        rewriter.setInsertionPoint(constOp);
        rewriter.replaceOpWithNewOp<hwarith::ConstantOp>(
            constOp, type, constOp.getValueAttr());
      }
    }
    return success();
  }
};

// Converts the selection between the constants 1 and 0 to a cast of the
// condition.
//
// This pattern is a workaround for the upstream pattern SelectToExtUI, which
// does the same using arith.extui, even though that operation does not support
// the non-signless integer types used by CoreDSL.
struct SelectOneOrZeroToCast : public OpRewritePattern<arith::SelectOp> {
  // The benefit must be higher than the one of the upstream pattern
  SelectOneOrZeroToCast(MLIRContext *ctx)
      : OpRewritePattern<arith::SelectOp>(ctx, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(op.getType());
    if (!type || type.isSignless() || type.getWidth() == 1) {
      return failure();
    }

    const bool isCondition = matchPattern(op.getTrueValue(), m_One()) &&
                             matchPattern(op.getFalseValue(), m_Zero());
    const bool isInverted = matchPattern(op.getTrueValue(), m_Zero()) &&
                            matchPattern(op.getFalseValue(), m_One());
    if (!isCondition && !isInverted) {
      return failure();
    }

    Location loc = op.getLoc();
    auto bitType = rewriter.getIntegerType(1, /*isSigned=*/false);
    Value bit =
        hwarith::CastOp::create(rewriter, loc, bitType, op.getCondition());
    if (isInverted) {
      Value one = hwarith::ConstantOp::create(
          rewriter, loc, bitType, rewriter.getIntegerAttr(bitType, 1));
      bit = XorOp::create(rewriter, loc, bit, one);
    }
    rewriter.replaceOpWithNewOp<CastOp>(op, type, bit);
    return success();
  }
};

} // namespace

void CoreDSLDialect::getCanonicalizationPatterns(
    RewritePatternSet &results) const {
  results.add<ConvertNonSignlessHWConstantToHWArith, SelectOneOrZeroToCast>(
      getContext());
}

#include "shortnail/Dialect/CoreDSL/CoreDSLDialect.cpp.inc"
#include "shortnail/Dialect/CoreDSL/CoreDSLEnums.cpp.inc"
#include "shortnail/Dialect/CoreDSL/CoreDSLInterfaces.cpp.inc"
