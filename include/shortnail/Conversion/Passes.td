//===-- Passes.td - Conversion pass definitions ------------*- tablegen -*-===//
//
// Copyright 2021 Embedded Systems and Applications Group
//                Department of Computer Science
//                Technical University of Darmstadt, Germany
//
//===----------------------------------------------------------------------===//

#ifndef SHORTNAIL_CONVERSION_PASSES_TD
#define SHORTNAIL_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def MergeIsax : Pass<"merge-multiple-isaxes", "mlir::ModuleOp"> {
  let summary = "Merge multiple MLIR CoreDSL files";
  let description = [{
    Merges multiple `coredsl.isax` operations within a module into a single
    unified `coredsl.isax` named "merged".

    Shared architectural state (core_x registers, core_pc, core_fp, core_mem
    address spaces) is deduplicated — one canonical declaration is kept and all
    references are remapped. The pass asserts that shared state elements have
    matching types and sizes across ISAXes.

    ISAX-private state (local registers, aliases, helper functions) is prefixed
    with "MERGED{N}" (where N is a per-ISAX index) to avoid name collisions,
    then moved into the merged ISAX. Instructions and always-blocks are moved
    directly.

    If only a single `coredsl.isax` is present, the pass is a no-op.
  }];
  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::mlir::func::FuncDialect"
  ];
}

def CoreDSLToPy : Pass<"coredsl-to-python", "::mlir::coredsl::ISAXOp"> {
  let summary = "Transpile CoreDSL to Python.";
  let description = [{
    Transpiles a `coredsl.isax` operation into a Python module suitable for use
    as a cocotb simulation model. Each instruction is emitted as a Python
    function that mirrors the CoreDSL behavior using bitwise operations on
    Python integers.

    CoreDSL operations (`coredsl.get`, `coredsl.set`, `coredsl.cast`,
    `coredsl.bitextract`, `coredsl.concat`, bitwise/shift/arithmetic ops) and
    `hwarith` operations are translated to their Python equivalents with
    explicit bit-width masking. Control flow (`scf.if`, `scf.for`) is lowered
    to Python `if`/`for` statements.

    Register and address space accesses are emitted as method calls on a
    simulation context object, enabling the generated Python to interface with
    the cocotb testbench infrastructure.
  }];
  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::circt::hw::HWDialect",
    "::circt::hwarith::HWArithDialect",
  ];
}

def CoreDSLLegalizeCF : Pass<"coredsl-legalize-cf", "::mlir::coredsl::ISAXOp"> {
  let summary = "Legalize cf operations by converting them to scf";
  let description = [{
    Converts all cf.switch operations to scf.if operations. To achieve this,
    the cf.switch statements are first converted to scf using the
    ControlFlowToSCF utility. The scf.index_switch operations resulting from
    this are then converted to a chain of scf.if
  }];

  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::circt::hwarith::HWArithDialect",
  ];
}

def CoreDSLExplodeStructRegisters : Pass<"coredsl-explode-struct-registers", "::mlir::coredsl::ISAXOp"> {
  let summary = "Divide struct registers into multiple scalar registers";
  let description = [{
    Replaces every `coredsl.register` with a struct type by one scalar register
    per (nested) struct member. Aliases of struct registers are divided in the
    same way.

    The new symbols are named "EXPLODED{N}_{REG}_{MEMBER}", or
    "EXPLODED{N}_{ALIAS}_{MEMBER}" for aliases, where N is an index that is
    unique per new symbol to avoid name collisions. The names of nested members
    are joined with "_".

    Accesses to a single element are rewritten to one access per member,
    combined with `hw.struct_create` and `hw.struct_extract`. Accesses to a
    range of elements use an unsigned integer instead of structs, so they are
    combined with `coredsl.concat` and `coredsl.bitextract`. The first member of
    each struct is located in the most significant bits.

    Passes that lower registers, such as `-coredsl-to-python`, only support
    scalar registers. Hence, this pass must run before them. Note that it only
    removes struct registers, not struct values: `hw.struct_create` and
    `hw.struct_extract` remain until canonicalization folds them, which is not
    possible for struct values that pass through control flow, e.g. `scf.if`.
    Use `-coredsl-explode-struct-values` afterwards to remove them.
  }];
  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::circt::hw::HWDialect",
  ];
}

def CoreDSLExplodeStructValues : Pass<"coredsl-explode-struct-values", "::mlir::coredsl::ISAXOp"> {
  let summary = "Divide struct values into multiple scalar values";
  let description = [{
    Replaces struct values by one scalar value per (nested) struct member. The
    following operations are supported:

    - `hw.struct_create`, `hw.struct_extract`, `hw.struct_explode`,
      `hw.struct_inject` and `hw.aggregate_constant`, which are removed
    - `arith.select`
    - `scf.if`, `scf.for`, `scf.while`, `scf.index_switch` and
      `scf.execute_region`
    - `cf.br`, `cf.cond_br` and `cf.switch`
    - `func.func`, `func.call` and `func.return`. Attributes of a struct argument
      or result are applied to all of its scalars.

    All other operations keep using structs: `hw.struct_create` and
    `hw.struct_extract` are inserted where they produce or use a struct. In
    particular, this applies to accesses of struct registers, so
    `-coredsl-explode-struct-registers` should run before this pass.

    Type aliases of structs, `func.constant` and `func.call_indirect` with struct
    types, and constant structs with members that are neither integers, arrays nor
    structs are not supported.

    Unreachable blocks are erased.

    Run this pass before any pass that canonicalizes, such as `-canonicalize`,
    `-inline` or `-coredsl-to-python`, because canonicalization does not support
    constant structs (https://github.com/llvm/circt/issues/11309).
  }];
  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::circt::hw::HWDialect",
    "::circt::hwarith::HWArithDialect",
  ];
}

def AnalyzeISAX : Pass<"analyze-isax", "mlir::ModuleOp"> {
  let summary = "Analyze CoreDSL ISAX MLIR and output structured YAML";
  let description = [{
    Analyzes CoreDSL MLIR (ShortNail dialect) and outputs a structured YAML
    description of each ISAX instruction's encoding, operand semantics, and
    side effects. Expects exactly one coredsl.ISAXOp in the module.
    The YAML is consumed by the Python patch generator (gen_patches.py).
  }];
  let dependentDialects = [
    "::mlir::coredsl::CoreDSLDialect",
    "::circt::hwarith::HWArithDialect",
    "::mlir::func::FuncDialect"
  ];
  let options = [
    Option<"outputPath", "output", "std::string", /*default=*/"\"\"",
           "Output path for the YAML analysis file">
  ];
}

#endif // SHORTNAIL_CONVERSION_PASSES_TD
