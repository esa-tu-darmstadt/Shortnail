// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "Switch"
coredsl.isax "Switch" {
  coredsl.register local @R : ui32

  // The result of the region has several scalars, and two cases share a successor
  // CHECK-LABEL: func.func @switch(
  // CHECK-SAME: %[[F:.*]]: i8, %[[C:.*]]: i1, %[[AX:.*]]: ui32, %[[AY:.*]]: si8, %[[BX:.*]]: ui32, %[[BY:.*]]: si8, %[[O:.*]]: ui4)
  func.func @switch(%f : i8, %c : i1, %a : !hw.struct<x: ui32, y: si8>, %b : !hw.struct<x: ui32, y: si8>, %o : ui4) -> (ui4, !hw.struct<x: ui32, y: si8>) {
    // CHECK: %[[R:.*]]:3 = scf.execute_region -> (ui4, ui32, si8) {
    // CHECK-NEXT: cf.switch %[[F]] : i8, [
    // CHECK-NEXT: default: ^[[END:.*]](%[[AX]], %[[AY]] : ui32, si8),
    // CHECK-NEXT: 1: ^[[END]](%[[BX]], %[[BY]] : ui32, si8),
    // CHECK-NEXT: 2: ^[[CASE:.*]]
    // CHECK-NEXT: ]
    // CHECK: ^[[CASE]]:
    // CHECK-NEXT: cf.cond_br %[[C]], ^[[END]](%[[AX]], %[[BY]] : ui32, si8), ^[[LAST:.*]]
    // CHECK: ^[[LAST]]:
    // CHECK-NEXT: cf.br ^[[END]](%[[BX]], %[[BY]] : ui32, si8)
    // CHECK: ^[[END]](%[[X:.*]]: ui32, %[[Y:.*]]: si8):
    // CHECK-NEXT: scf.yield %[[O]], %[[X]], %[[Y]] : ui4, ui32, si8
    // CHECK-NEXT: }
    // CHECK-NEXT: return %[[R]]#0, %[[R]]#1, %[[R]]#2 : ui4, ui32, si8
    %0:2 = scf.execute_region -> (ui4, !hw.struct<x: ui32, y: si8>) {
      cf.switch %f : i8, [
        default: ^end(%a : !hw.struct<x: ui32, y: si8>),
        1: ^end(%b : !hw.struct<x: ui32, y: si8>),
        2: ^case
      ]
    ^case:
      %x = hw.struct_extract %a["x"] : !hw.struct<x: ui32, y: si8>
      %1 = hw.struct_inject %b["x"], %x : !hw.struct<x: ui32, y: si8>
      cf.cond_br %c, ^end(%1 : !hw.struct<x: ui32, y: si8>), ^last
    ^last:
      cf.br ^end(%b : !hw.struct<x: ui32, y: si8>)
    ^end(%2 : !hw.struct<x: ui32, y: si8>):
      scf.yield %o, %2 : ui4, !hw.struct<x: ui32, y: si8>
    }
    return %0#0, %0#1 : ui4, !hw.struct<x: ui32, y: si8>
  }

  // CHECK-LABEL: coredsl.instruction @instruction(
  // CHECK-SAME: %[[A:.*]] : ui32)
  coredsl.instruction @instruction(%a : ui32) {
    // CHECK: %[[Y:.*]] = coredsl.cast %[[A]] : ui32 to si8
    // CHECK: %[[F:.*]] = hwarith.cast
    // CHECK-NEXT: cf.switch %[[F]] : i8, [
    // CHECK-NEXT: default: ^[[END:.*]](%[[A]], %[[Y]] : ui32, si8)
    // CHECK: ^[[END]](%[[X:.*]]: ui32, %{{.*}}: si8):
    // CHECK-NEXT: coredsl.set @R = %[[X]] : ui32
    %y = coredsl.cast %a : ui32 to si8
    %0 = hw.struct_create (%a, %y) : !hw.struct<x: ui32, y: si8>
    %f = hwarith.cast %a : (ui32) -> i8
    cf.switch %f : i8, [
      default: ^end(%0 : !hw.struct<x: ui32, y: si8>)
    ]
  ^end(%1 : !hw.struct<x: ui32, y: si8>):
    %x = hw.struct_extract %1["x"] : !hw.struct<x: ui32, y: si8>
    coredsl.set @R = %x : ui32
    coredsl.end
  }
}
