// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct --implicit-check-not=hw.aggregate

// CHECK-LABEL: coredsl.isax "Unreachable"
coredsl.isax "Unreachable" {
  // CHECK-LABEL: func.func @unreachable(
  // CHECK-SAME: %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @unreachable(%s : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK-NEXT: cf.br ^[[END:.*]](%[[X]], %[[Y]] : ui32, si8)
    // CHECK-NEXT: ^[[END]](%[[EX:.*]]: ui32, %[[EY:.*]]: si8):
    // CHECK-NEXT: return %[[EX]], %[[EY]] : ui32, si8
    // CHECK-NEXT: }
    cf.br ^end(%s : !hw.struct<x: ui32, y: si8>)
  ^dead:
    cf.br ^end(%s : !hw.struct<x: ui32, y: si8>)
  ^end(%0 : !hw.struct<x: ui32, y: si8>):
    return %0 : !hw.struct<x: ui32, y: si8>
  }
}
