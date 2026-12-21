// RUN: shortnail-opt %s -coredsl-explode-struct-registers -canonicalize | shortnail-opt | FileCheck %s

// All struct operations fold away when only members of registers are modified
// CHECK-LABEL: coredsl.isax "Canonicalize"
coredsl.isax "Canonicalize" {
  coredsl.register local @R : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
  coredsl.register local @SCALAR : ui32

  // CHECK-LABEL: func.func @modifyNestedMember
  // CHECK-SAME: %[[V:[^:]*]]: si8
  func.func @modifyNestedMember(%v : si8) {
    // CHECK-NOT: hw.struct
    // CHECK: %[[B:.*]] = coredsl.get @EXPLODED0_R_a_b : ui32
    // CHECK: %[[D:.*]] = coredsl.get @EXPLODED2_R_d : ui32
    // CHECK-NOT: hw.struct
    // CHECK: coredsl.set @EXPLODED0_R_a_b = %[[B]] : ui32
    // CHECK-NEXT: coredsl.set @EXPLODED1_R_a_c = %[[V]] : si8
    // CHECK-NEXT: coredsl.set @EXPLODED2_R_d = %[[D]] : ui32
    // CHECK-NEXT: return
    %0 = coredsl.get @R : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    %1 = hw.struct_extract %0["a"] : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    %2 = hw.struct_inject %1["c"], %v : !hw.struct<b: ui32, c: si8>
    %3 = hw.struct_inject %0["a"], %2 : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    coredsl.set @R = %3 : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    return
  }

  // CHECK-LABEL: func.func @memberToScalar
  func.func @memberToScalar() {
    // CHECK-NOT: hw.struct
    // CHECK: %[[D:.*]] = coredsl.get @EXPLODED2_R_d : ui32
    // CHECK-NEXT: coredsl.set @SCALAR = %[[D]] : ui32
    %0 = coredsl.get @R : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    %1 = hw.struct_extract %0["d"] : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui32>
    coredsl.set @SCALAR = %1 : ui32
    return
  }
}
