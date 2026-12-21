// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "SCF"
coredsl.isax "SCF" {
  // CHECK-LABEL: func.func @if(
  // CHECK-SAME: %[[C:.*]]: i1, %[[AX:.*]]: ui32, %[[AY:.*]]: si8, %[[BX:.*]]: ui32, %[[BY:.*]]: si8)
  func.func @if(%c : i1, %a : !hw.struct<x: ui32, y: si8>, %b : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK: %[[R:.*]]:2 = scf.if %[[C]] -> (ui32, si8) {
    // CHECK-NEXT: scf.yield %[[AX]], %[[AY]] : ui32, si8
    // CHECK-NEXT: } else {
    // CHECK-NEXT: scf.yield %[[BX]], %[[BY]] : ui32, si8
    // CHECK-NEXT: }
    // CHECK-NEXT: return %[[R]]#0, %[[R]]#1 : ui32, si8
    %0 = scf.if %c -> !hw.struct<x: ui32, y: si8> {
      scf.yield %a : !hw.struct<x: ui32, y: si8>
    } else {
      scf.yield %b : !hw.struct<x: ui32, y: si8>
    }
    return %0 : !hw.struct<x: ui32, y: si8>
  }

  // CHECK-LABEL: func.func @for(
  // CHECK-SAME: %[[LB:.*]]: index, %[[UB:.*]]: index, %[[STEP:.*]]: index, %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @for(%lb : index, %ub : index, %step : index, %s : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK: %[[R:.*]]:2 = scf.for %[[I:.*]] = %[[LB]] to %[[UB]] step %[[STEP]]
    // CHECK-SAME: iter_args(%[[SX:.*]] = %[[X]], %[[SY:.*]] = %[[Y]]) -> (ui32, si8) {
    // CHECK-NEXT: %[[NX:.*]] = coredsl.cast %[[SY]] : si8 to ui32
    // CHECK-NEXT: scf.yield %[[NX]], %[[SY]] : ui32, si8
    // CHECK-NEXT: }
    // CHECK-NEXT: return %[[R]]#0, %[[R]]#1 : ui32, si8
    %0 = scf.for %i = %lb to %ub step %step iter_args(%it = %s) -> !hw.struct<x: ui32, y: si8> {
      %y = hw.struct_extract %it["y"] : !hw.struct<x: ui32, y: si8>
      %x = coredsl.cast %y : si8 to ui32
      %1 = hw.struct_inject %it["x"], %x : !hw.struct<x: ui32, y: si8>
      scf.yield %1 : !hw.struct<x: ui32, y: si8>
    }
    return %0 : !hw.struct<x: ui32, y: si8>
  }

  // The types before and after the condition differ
  // CHECK-LABEL: func.func @while(
  // CHECK-SAME: %[[C:.*]]: i1, %[[X:.*]]: ui32, %[[Y:.*]]: si8, %[[V:.*]]: ui8)
  func.func @while(%c : i1, %s : !hw.struct<x: ui32, y: si8>, %v : ui8) -> ui8 {
    // CHECK: %[[R:.*]]:2 = scf.while (%[[SX:.*]] = %[[X]], %[[SY:.*]] = %[[Y]]) : (ui32, si8) -> (ui8, si8) {
    // CHECK-NEXT: scf.condition(%[[C]]) %[[V]], %[[SY]] : ui8, si8
    // CHECK-NEXT: } do {
    // CHECK-NEXT: ^bb0(%[[DV:.*]]: ui8, %[[DY:.*]]: si8):
    // CHECK-NEXT: %[[NX:.*]] = coredsl.cast %[[DV]] : ui8 to ui32
    // CHECK-NEXT: scf.yield %[[NX]], %[[DY]] : ui32, si8
    // CHECK-NEXT: }
    // CHECK-NEXT: return %[[R]]#0 : ui8
    %0 = scf.while (%it = %s) : (!hw.struct<x: ui32, y: si8>) -> !hw.struct<v: ui8, y: si8> {
      %y = hw.struct_extract %it["y"] : !hw.struct<x: ui32, y: si8>
      %1 = hw.struct_create (%v, %y) : !hw.struct<v: ui8, y: si8>
      scf.condition(%c) %1 : !hw.struct<v: ui8, y: si8>
    } do {
    ^bb0(%it : !hw.struct<v: ui8, y: si8>):
      %w, %y = hw.struct_explode %it : !hw.struct<v: ui8, y: si8>
      %x = coredsl.cast %w : ui8 to ui32
      %1 = hw.struct_create (%x, %y) : !hw.struct<x: ui32, y: si8>
      scf.yield %1 : !hw.struct<x: ui32, y: si8>
    }
    %1 = hw.struct_extract %0["v"] : !hw.struct<v: ui8, y: si8>
    return %1 : ui8
  }

  // CHECK-LABEL: func.func @index_switch(
  // CHECK-SAME: %[[I:.*]]: index, %[[AX:.*]]: ui32, %[[AY:.*]]: si8, %[[BX:.*]]: ui32, %[[BY:.*]]: si8)
  func.func @index_switch(%i : index, %a : !hw.struct<x: ui32, y: si8>, %b : !hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
    // CHECK: %[[R:.*]]:2 = scf.index_switch %[[I]] -> ui32, si8
    // CHECK-NEXT: case 1 {
    // CHECK-NEXT: scf.yield %[[AX]], %[[AY]] : ui32, si8
    // CHECK: default {
    // CHECK-NEXT: scf.yield %[[BX]], %[[BY]] : ui32, si8
    // CHECK: return %[[R]]#0, %[[R]]#1 : ui32, si8
    %0 = scf.index_switch %i -> !hw.struct<x: ui32, y: si8>
    case 1 {
      scf.yield %a : !hw.struct<x: ui32, y: si8>
    }
    default {
      scf.yield %b : !hw.struct<x: ui32, y: si8>
    }
    return %0 : !hw.struct<x: ui32, y: si8>
  }
}
