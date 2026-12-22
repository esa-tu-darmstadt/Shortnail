// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "Constants"
coredsl.isax "Constants" {
  // The structs must not be folded to constants with invalid types
  // CHECK-LABEL: func.func @create(
  func.func @create() -> (!hw.struct<x: ui32, y: si8>, si8) {
    // CHECK-DAG: %[[X:.*]] = hwarith.constant 1 : ui32
    // CHECK-DAG: %[[Y:.*]] = hwarith.constant -2 : si8
    // CHECK: return %[[X]], %[[Y]], %[[Y]] : ui32, si8, si8
    %x = hwarith.constant 1 : ui32
    %y = hwarith.constant -2 : si8
    %0 = hw.struct_create (%x, %y) : !hw.struct<x: ui32, y: si8>
    %1 = hw.struct_extract %0["y"] : !hw.struct<x: ui32, y: si8>
    return %0, %1 : !hw.struct<x: ui32, y: si8>, si8
  }

  // CHECK-LABEL: func.func @aggregate(
  func.func @aggregate() -> (!hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>, ui32, i3) {
    // CHECK-DAG: %[[A:.*]] = hwarith.constant 3 : ui4
    // CHECK-DAG: %[[X:.*]] = hwarith.constant 1 : ui32
    // CHECK-DAG: %[[Y:.*]] = hwarith.constant -2 : si8
    // CHECK-DAG: %[[I:.*]] = hw.constant 2 : i3
    // CHECK: return %[[A]], %[[X]], %[[Y]], %[[X]], %[[I]] : ui4, ui32, si8, ui32, i3
    %0 = hw.aggregate_constant [3 : ui4, [1 : ui32, -2 : si8]] : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>
    %a, %s = hw.struct_explode %0 : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>
    %x = hw.struct_extract %s["x"] : !hw.struct<x: ui32, y: si8>
    %1 = hw.aggregate_constant [2 : i3] : !hw.struct<i: i3>
    %i = hw.struct_extract %1["i"] : !hw.struct<i: i3>
    return %0, %x, %i : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>, ui32, i3
  }

  // The constants use the signedness of the members, not of the attributes
  // CHECK-LABEL: func.func @signedness(
  func.func @signedness() -> !hw.struct<x: si8, y: i8> {
    // CHECK-DAG: %[[X:.*]] = hwarith.constant -1 : si8
    // CHECK-DAG: %[[Y:.*]] = hw.constant 4 : i8
    // CHECK: return %[[X]], %[[Y]] : si8, i8
    %0 = hw.aggregate_constant [-1 : i8, 4 : si8] : !hw.struct<x: si8, y: i8>
    return %0 : !hw.struct<x: si8, y: i8>
  }

  // Arrays are not divided
  // CHECK-LABEL: func.func @array(
  func.func @array() -> !hw.struct<x: ui8, a: !hw.array<2xi4>> {
    // CHECK-DAG: %[[X:.*]] = hwarith.constant 1 : ui8
    // CHECK-DAG: %[[A:.*]] = hw.aggregate_constant [2 : i4, 3 : i4] : !hw.array<2xi4>
    // CHECK: return %[[X]], %[[A]] : ui8, !hw.array<2xi4>
    %0 = hw.aggregate_constant [1 : ui8, [2 : i4, 3 : i4]] : !hw.struct<x: ui8, a: !hw.array<2xi4>>
    return %0 : !hw.struct<x: ui8, a: !hw.array<2xi4>>
  }
}
