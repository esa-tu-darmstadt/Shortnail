// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// CHECK-LABEL: coredsl.isax "Registers"
coredsl.isax "Registers" {
  // CHECK-NEXT: coredsl.register local @EXPLODED0_FLAT_x  : ui32
  // CHECK-NEXT: coredsl.register local @EXPLODED1_FLAT_y  : si8
  coredsl.register local @FLAT : !hw.struct<x: ui32, y: si8>
  // CHECK-NEXT: coredsl.register local @EXPLODED2_NESTED_a_b_x  : ui32
  // CHECK-NEXT: coredsl.register local @EXPLODED3_NESTED_a_c  : si8
  // CHECK-NEXT: coredsl.register local @EXPLODED4_NESTED_d  : ui4
  coredsl.register local @NESTED : !hw.struct<a: !hw.struct<b: !hw.struct<x: ui32>, c: si8>, d: ui4>
  // CHECK-NEXT: coredsl.register local @EXPLODED5_ARRAY_x[5]  : ui32
  // CHECK-NEXT: coredsl.register local @EXPLODED6_ARRAY_y[5]  : si8
  coredsl.register local @ARRAY[5] : !hw.struct<x: ui32, y: si8>
  // CHECK-NEXT: coredsl.register local const volatile @EXPLODED7_QUALIFIED_x  : ui32
  coredsl.register local const volatile @QUALIFIED : !hw.struct<x: ui32>

  // Scalar state elements are not modified
  // CHECK-NEXT: coredsl.register core_x @X[32]  : ui32
  coredsl.register core_x @X[32] : ui32
  // CHECK-NEXT: coredsl.register local @SCALAR = 42 : ui32
  coredsl.register local @SCALAR = 42 : ui32
}
