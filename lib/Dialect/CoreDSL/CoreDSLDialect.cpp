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
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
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

} // namespace

void CoreDSLDialect::getCanonicalizationPatterns(
    RewritePatternSet &results) const {
  results.add<ConvertNonSignlessHWConstantToHWArith>(getContext());
}

#include "shortnail/Dialect/CoreDSL/CoreDSLDialect.cpp.inc"
#include "shortnail/Dialect/CoreDSL/CoreDSLEnums.cpp.inc"
#include "shortnail/Dialect/CoreDSL/CoreDSLInterfaces.cpp.inc"
