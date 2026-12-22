// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "StructOps"
coredsl.isax "StructOps" {
  // CHECK-LABEL: func.func @createExtract(
  // CHECK-SAME: %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @createExtract(%x : ui32, %y : si8) -> si8 {
    // CHECK-NEXT: return %[[Y]] : si8
    %0 = hw.struct_create (%x, %y) : !hw.struct<x: ui32, y: si8>
    %1 = hw.struct_extract %0["y"] : !hw.struct<x: ui32, y: si8>
    return %1 : si8
  }

  // CHECK-LABEL: func.func @nested(
  // CHECK-SAME: %[[A:.*]]: ui4, %[[X:.*]]: ui32, %[[Y:.*]]: si8, %[[B:.*]]: ui2, %[[NX:.*]]: ui32, %[[NY:.*]]: si8)
  // CHECK-SAME: -> (ui4, ui32, si8, ui2, ui2, ui32)
  func.func @nested(%n : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>, b: ui2>, %s : !hw.struct<x: ui32, y: si8>) -> (!hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>, b: ui2>, ui2, ui32) {
    // CHECK-NEXT: return %[[A]], %[[NX]], %[[NY]], %[[B]], %[[B]], %[[X]] : ui4, ui32, si8, ui2, ui2, ui32
    %0 = hw.struct_inject %n["s"], %s : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>, b: ui2>
    %a, %os, %b = hw.struct_explode %n : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>, b: ui2>
    %x = hw.struct_extract %os["x"] : !hw.struct<x: ui32, y: si8>
    return %0, %b, %x : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>, b: ui2>, ui2, ui32
  }

  // CHECK-LABEL: func.func @extractStruct(
  // CHECK-SAME: %[[A:.*]]: ui4, %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @extractStruct(%n : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK-NEXT: return %[[X]], %[[Y]] : ui32, si8
    %0 = hw.struct_extract %n["s"] : !hw.struct<a: ui4, s: !hw.struct<x: ui32, y: si8>>
    return %0 : !hw.struct<x: ui32, y: si8>
  }

  // CHECK-LABEL: func.func @select(
  // CHECK-SAME: %[[C:.*]]: i1, %[[AX:.*]]: ui32, %[[AY:.*]]: si8, %[[BX:.*]]: ui32, %[[BY:.*]]: si8)
  func.func @select(%c : i1, %a : !hw.struct<x: ui32, y: si8>, %b : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK-NEXT: %[[X:.*]] = arith.select %[[C]], %[[AX]], %[[BX]] : ui32
    // CHECK-NEXT: %[[Y:.*]] = arith.select %[[C]], %[[AY]], %[[BY]] : si8
    // CHECK-NEXT: return %[[X]], %[[Y]] : ui32, si8
    %0 = arith.select %c, %a, %b : !hw.struct<x: ui32, y: si8>
    return %0 : !hw.struct<x: ui32, y: si8>
  }

  // Members with a type alias are scalars like any other member
  // CHECK-LABEL: func.func @aliasMember(
  // CHECK-SAME: %[[A:.*]]: !hw.typealias<@scope::@T, i8>, %[[B:.*]]: ui8)
  func.func @aliasMember(%a : !hw.typealias<@scope::@T, i8>, %b : ui8) -> (!hw.typealias<@scope::@T, i8>, ui8) {
    // CHECK-NEXT: return %[[A]], %[[B]]
    %0 = hw.struct_create (%a, %b) : !hw.struct<a: !hw.typealias<@scope::@T, i8>, b: ui8>
    %1 = hw.struct_extract %0["a"] : !hw.struct<a: !hw.typealias<@scope::@T, i8>, b: ui8>
    %2 = hw.struct_extract %0["b"] : !hw.struct<a: !hw.typealias<@scope::@T, i8>, b: ui8>
    return %1, %2 : !hw.typealias<@scope::@T, i8>, ui8
  }
}
