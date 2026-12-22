// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// CHECK-LABEL: coredsl.isax "SingleElementAccess"
coredsl.isax "SingleElementAccess" {
  coredsl.register local @R : !hw.struct<x: ui32, y: si8>
  coredsl.register local @NESTED : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4>
  coredsl.register local @ARRAY[8] : !hw.struct<x: ui32>

  // CHECK-LABEL: func.func @get
  func.func @get() -> !hw.struct<x: ui32, y: si8> {
    // CHECK-NEXT: %[[X:.*]] = coredsl.get @EXPLODED0_R_x : ui32
    // CHECK-NEXT: %[[Y:.*]] = coredsl.get @EXPLODED1_R_y : si8
    // CHECK-NEXT: %[[S:.*]] = hw.struct_create (%[[X]], %[[Y]]) : !hw.struct<x: ui32, y: si8>
    // CHECK-NEXT: return %[[S]]
    %0 = coredsl.get @R : !hw.struct<x: ui32, y: si8>
    return %0 : !hw.struct<x: ui32, y: si8>
  }

  // CHECK-LABEL: func.func @set
  // CHECK-SAME: %[[V:[^:]*]]: !hw.struct
  func.func @set(%v : !hw.struct<x: ui32, y: si8>) {
    // CHECK-NEXT: %[[X:.*]] = hw.struct_extract %[[V]]["x"]
    // CHECK-NEXT: %[[Y:.*]] = hw.struct_extract %[[V]]["y"]
    // CHECK-NEXT: coredsl.set @EXPLODED0_R_x = %[[X]] : ui32
    // CHECK-NEXT: coredsl.set @EXPLODED1_R_y = %[[Y]] : si8
    // CHECK-NEXT: return
    coredsl.set @R = %v : !hw.struct<x: ui32, y: si8>
    return
  }

  // CHECK-LABEL: func.func @getNested
  func.func @getNested() -> !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4> {
    // CHECK-NEXT: %[[B:.*]] = coredsl.get @EXPLODED2_NESTED_a_b : ui32
    // CHECK-NEXT: %[[C:.*]] = coredsl.get @EXPLODED3_NESTED_a_c : si8
    // CHECK-NEXT: %[[D:.*]] = coredsl.get @EXPLODED4_NESTED_d : ui4
    // CHECK-NEXT: %[[A:.*]] = hw.struct_create (%[[B]], %[[C]]) : !hw.struct<b: ui32, c: si8>
    // CHECK-NEXT: %[[S:.*]] = hw.struct_create (%[[A]], %[[D]])
    // CHECK-NEXT: return %[[S]]
    %0 = coredsl.get @NESTED : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4>
    return %0 : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4>
  }

  // CHECK-LABEL: func.func @setNested
  // CHECK-SAME: %[[V:[^:]*]]: !hw.struct
  func.func @setNested(%v : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4>) {
    // CHECK-NEXT: %[[A:.*]] = hw.struct_extract %[[V]]["a"]
    // CHECK-NEXT: %[[B:.*]] = hw.struct_extract %[[A]]["b"]
    // CHECK-NEXT: %[[C:.*]] = hw.struct_extract %[[A]]["c"]
    // CHECK-NEXT: %[[D:.*]] = hw.struct_extract %[[V]]["d"]
    // CHECK-NEXT: coredsl.set @EXPLODED2_NESTED_a_b = %[[B]] : ui32
    // CHECK-NEXT: coredsl.set @EXPLODED3_NESTED_a_c = %[[C]] : si8
    // CHECK-NEXT: coredsl.set @EXPLODED4_NESTED_d = %[[D]] : ui4
    coredsl.set @NESTED = %v : !hw.struct<a: !hw.struct<b: ui32, c: si8>, d: ui4>
    return
  }

  // CHECK-LABEL: func.func @indices
  // CHECK-SAME: %[[I:[^:]*]]: ui3
  func.func @indices(%i : ui3) {
    // CHECK: coredsl.get @EXPLODED5_ARRAY_x[%[[I]] : ui3] : ui32
    %0 = coredsl.get @ARRAY[%i : ui3] : !hw.struct<x: ui32>
    // CHECK: coredsl.set @EXPLODED5_ARRAY_x[2] =
    coredsl.set @ARRAY[2] = %0 : !hw.struct<x: ui32>
    // CHECK: coredsl.get @EXPLODED5_ARRAY_x[%[[I]] : ui3, -1] : ui32
    %1 = coredsl.get @ARRAY[%i : ui3, -1] : !hw.struct<x: ui32>
    // Ranges with equal bounds access a single element
    // CHECK: coredsl.get @EXPLODED5_ARRAY_x[3] : ui32
    // CHECK-NEXT: hw.struct_create
    %2 = coredsl.get @ARRAY[3:3] : !hw.struct<x: ui32>
    // CHECK: hw.struct_extract
    // CHECK-NEXT: coredsl.set @EXPLODED5_ARRAY_x[%[[I]] : ui3, 1] =
    coredsl.set @ARRAY[%i : ui3, 1:1] = %2 : !hw.struct<x: ui32>
    return
  }
}
