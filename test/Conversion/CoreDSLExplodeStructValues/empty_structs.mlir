// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// Empty structs are removed without a replacement
// CHECK-LABEL: coredsl.isax "EmptyStructs"
coredsl.isax "EmptyStructs" {
  // CHECK-LABEL: func.func @empty(
  // CHECK-SAME: %[[C:.*]]: i1, %[[V:.*]]: ui8) -> ui8
  func.func @empty(%c : i1, %e : !hw.struct<>, %v : ui8) -> (!hw.struct<>, ui8) {
    // CHECK: %[[R:.*]] = scf.if %[[C]] -> (ui8) {
    // CHECK-NEXT: scf.yield %[[V]] : ui8
    // CHECK: return %[[R]] : ui8
    %0 = hw.struct_create () : !hw.struct<>
    %1 = hw.struct_create (%0, %v) : !hw.struct<e: !hw.struct<>, v: ui8>
    %2 = arith.select %c, %e, %0 : !hw.struct<>
    %3, %4 = scf.if %c -> (!hw.struct<>, !hw.struct<e: !hw.struct<>, v: ui8>) {
      scf.yield %2, %1 : !hw.struct<>, !hw.struct<e: !hw.struct<>, v: ui8>
    } else {
      scf.yield %e, %1 : !hw.struct<>, !hw.struct<e: !hw.struct<>, v: ui8>
    }
    %5 = hw.struct_extract %4["v"] : !hw.struct<e: !hw.struct<>, v: ui8>
    return %3, %5 : !hw.struct<>, ui8
  }
}
