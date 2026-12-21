// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// Aliases of struct registers are exploded alongside the registers
// CHECK-LABEL: coredsl.isax "Aliases"
coredsl.isax "Aliases" {
  // CHECK-DAG: coredsl.register local @EXPLODED0_REGS_x[8]  : ui32
  // CHECK-DAG: coredsl.register local @EXPLODED1_REGS_n_y[8]  : si16
  coredsl.register local @REGS[8] : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
  // CHECK-DAG: coredsl.register local @SCALARS[8]  : ui32
  coredsl.register local @SCALARS[8] : ui32

  // CHECK-DAG: coredsl.alias @EXPLODED2_RANGE_x = @EXPLODED0_REGS_x[5:2] {foo.keep}
  // CHECK-DAG: coredsl.alias @EXPLODED3_RANGE_n_y = @EXPLODED1_REGS_n_y[5:2] {foo.keep}
  coredsl.alias @RANGE = @REGS[5:2] {foo.keep}
  // CHECK-DAG: coredsl.alias const @EXPLODED4_SINGLE_x = @EXPLODED0_REGS_x[7]
  // CHECK-DAG: coredsl.alias const @EXPLODED5_SINGLE_n_y = @EXPLODED1_REGS_n_y[7]
  coredsl.alias const @SINGLE = @REGS[7]
  // CHECK-DAG: coredsl.alias @SCALAR_ALIAS = @SCALARS[3:0]
  coredsl.alias @SCALAR_ALIAS = @SCALARS[3:0]

  // CHECK-LABEL: func.func @accesses
  // CHECK-SAME: %[[I:.*]]: ui2
  func.func @accesses(%i : ui2) {
    // CHECK: %[[X:.*]] = coredsl.get @EXPLODED4_SINGLE_x : ui32
    // CHECK: %[[Y:.*]] = coredsl.get @EXPLODED5_SINGLE_n_y : si16
    // CHECK: hw.struct_create (%[[Y]])
    // CHECK: hw.struct_create (%[[X]], %{{.*}})
    %0 = coredsl.get @SINGLE : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
    // CHECK: coredsl.set @EXPLODED2_RANGE_x[%[[I]] : ui2] =
    // CHECK: coredsl.set @EXPLODED3_RANGE_n_y[%[[I]] : ui2] =
    coredsl.set @RANGE[%i : ui2] = %0 : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
    // The index is limited by the range of the alias, not by the register
    // CHECK: coredsl.get @EXPLODED2_RANGE_x[%[[I]] : ui2] : ui32
    // CHECK: coredsl.get @EXPLODED3_RANGE_n_y[%[[I]] : ui2] : si16
    // CHECK: %[[ADD:.*]] = hwarith.add %[[I]], %{{.*}} : (ui2, ui1) -> ui3
    // CHECK: %[[IDX:.*]] = hwarith.cast %[[ADD]] : (ui3) -> ui2
    // CHECK: coredsl.get @EXPLODED2_RANGE_x[%[[IDX]] : ui2] : ui32
    // CHECK: coredsl.get @EXPLODED3_RANGE_n_y[%[[IDX]] : ui2] : si16
    %1 = coredsl.get @RANGE[%i : ui2, 0:1] : ui96
    return
  }
}

// Flattened names neither clash with each other nor with existing symbols
// CHECK-LABEL: coredsl.isax "Names"
coredsl.isax "Names" {
  // CHECK: coredsl.register local @EXPLODED1_R_a_b  : ui32
  // CHECK: coredsl.register local @EXPLODED2_R_a_b  : ui8
  coredsl.register local @R : !hw.struct<a: !hw.struct<b: ui32>, a_b: ui8>
  // CHECK: coredsl.register local @R_a_b  : ui32
  coredsl.register local @R_a_b : ui32
  // CHECK: coredsl.register local @EXPLODED0_R_a_b  : ui32
  coredsl.register local @EXPLODED0_R_a_b : ui32

  // CHECK-LABEL: func.func @access
  func.func @access() {
    // CHECK: %[[INNER:.*]] = coredsl.get @EXPLODED1_R_a_b : ui32
    // CHECK: %[[OUTER:.*]] = coredsl.get @EXPLODED2_R_a_b : ui8
    // CHECK: coredsl.set @EXPLODED1_R_a_b = %{{.*}} : ui32
    // CHECK: coredsl.set @EXPLODED2_R_a_b = %{{.*}} : ui8
    %0 = coredsl.get @R : !hw.struct<a: !hw.struct<b: ui32>, a_b: ui8>
    coredsl.set @R = %0 : !hw.struct<a: !hw.struct<b: ui32>, a_b: ui8>
    return
  }
}

// Discardable attributes are kept on every new register
// CHECK-LABEL: coredsl.isax "Attributes"
coredsl.isax "Attributes" {
  // CHECK: coredsl.register local volatile @EXPLODED0_R_x[4]  : ui32 {foo.keep = 1 : i32}
  // CHECK: coredsl.register local volatile @EXPLODED1_R_y[4]  : ui8 {foo.keep = 1 : i32}
  coredsl.register local volatile @R[4] : !hw.struct<x: ui32, y: ui8> {foo.keep = 1 : i32}
}
