// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "Functions"
coredsl.isax "Functions" {
  // CHECK-LABEL: func.func @callee(
  // CHECK-SAME: %[[X:.*]]: ui32, %[[Y:.*]]: si8) -> (ui32, si8)
  func.func @callee(%s : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK-NEXT: return %[[X]], %[[Y]] : ui32, si8
    return %s : !hw.struct<x: ui32, y: si8>
  }

  // CHECK-LABEL: func.func @caller(
  // CHECK-SAME: %[[X:.*]]: ui32, %[[Y:.*]]: si8) -> si8
  func.func @caller(%x : ui32, %y : si8) -> si8 {
    // CHECK-NEXT: %[[R:.*]]:2 = call @callee(%[[X]], %[[Y]]) : (ui32, si8) -> (ui32, si8)
    // CHECK-NEXT: return %[[R]]#1 : si8
    %0 = hw.struct_create (%x, %y) : !hw.struct<x: ui32, y: si8>
    %1 = func.call @callee(%0) : (!hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8>
    %2 = hw.struct_extract %1["y"] : !hw.struct<x: ui32, y: si8>
    return %2 : si8
  }
}
