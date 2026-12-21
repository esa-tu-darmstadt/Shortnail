// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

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
    // CHECK: coredsl.get @EXPLODED1_R_a_b : ui32
    // CHECK: coredsl.get @EXPLODED2_R_a_b : ui8
    %0 = coredsl.get @R : !hw.struct<a: !hw.struct<b: ui32>, a_b: ui8>
    // CHECK: coredsl.set @EXPLODED1_R_a_b = %{{.*}} : ui32
    // CHECK: coredsl.set @EXPLODED2_R_a_b = %{{.*}} : ui8
    coredsl.set @R = %0 : !hw.struct<a: !hw.struct<b: ui32>, a_b: ui8>
    // CHECK: coredsl.get @R_a_b : ui32
    %1 = coredsl.get @R_a_b : ui32
    return
  }
}
