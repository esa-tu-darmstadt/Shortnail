// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --implicit-check-not=hw.struct --implicit-check-not=hw.aggregate

// CHECK-LABEL: coredsl.isax "Attributes"
coredsl.isax "Attributes" {
  // CHECK: func.func private @decl(ui32 {test.a}, si8 {test.a}, ui8 {test.b}) -> (ui8 {test.c}, ui32 {test.d}, si8 {test.d}) attributes {test.f}
  func.func private @decl(!hw.struct<x: ui32, y: si8> {test.a}, ui8 {test.b}) -> (ui8 {test.c}, !hw.struct<x: ui32, y: si8> {test.d}) attributes {test.f}

  // CHECK-LABEL: func.func @ops(
  func.func @ops(%s : !hw.struct<x: ui32, y: si8>, %v : ui8, %c : i1, %i : index) {
    // CHECK: call @decl(%{{.*}}) {no_inline, test.call} : (ui32, si8, ui8) -> (ui8, ui32, si8)
    %0:2 = func.call @decl(%s, %v) {no_inline, test.call} : (!hw.struct<x: ui32, y: si8>, ui8) -> (ui8, !hw.struct<x: ui32, y: si8>)
    // CHECK-COUNT-2: arith.select {{.*}} {test.select}
    %1 = arith.select %c, %s, %0#1 {test.select} : !hw.struct<x: ui32, y: si8>
    // CHECK: scf.if
    // CHECK: } {test.if}
    %2 = scf.if %c -> !hw.struct<x: ui32, y: si8> {
      scf.yield %1 : !hw.struct<x: ui32, y: si8>
    } else {
      scf.yield %s : !hw.struct<x: ui32, y: si8>
    } {test.if}
    // CHECK: scf.for
    // CHECK: } {test.for}
    %3 = scf.for %j = %i to %i step %i iter_args(%it = %2) -> !hw.struct<x: ui32, y: si8> {
      scf.yield %it : !hw.struct<x: ui32, y: si8>
    } {test.for}
    // CHECK: scf.while
    // CHECK: } attributes {test.while}
    %4 = scf.while (%it = %3) : (!hw.struct<x: ui32, y: si8>) -> !hw.struct<x: ui32, y: si8> {
      scf.condition(%c) %it : !hw.struct<x: ui32, y: si8>
    } do {
    ^bb0(%it : !hw.struct<x: ui32, y: si8>):
      scf.yield %it : !hw.struct<x: ui32, y: si8>
    } attributes {test.while}
    // CHECK: scf.execute_region -> (ui32, si8) no_inline
    // CHECK: } {test.region}
    %5 = scf.execute_region -> !hw.struct<x: ui32, y: si8> no_inline {
      scf.yield %4 : !hw.struct<x: ui32, y: si8>
    } {test.region}
    // CHECK: scf.index_switch %{{.*}} {test.index_switch} -> ui32, si8
    %6 = scf.index_switch %i {test.index_switch} -> !hw.struct<x: ui32, y: si8>
    default {
      scf.yield %5 : !hw.struct<x: ui32, y: si8>
    }
    // The call can only have argument and result attributes in the generic form
    // CHECK: arg_attrs = [{test.a}, {test.a}, {test.b}]
    // CHECK-SAME: res_attrs = [{test.c}, {test.d}, {test.d}]
    %7:2 = "func.call"(%s, %v) {callee = @decl, arg_attrs = [{test.a}, {test.b}], res_attrs = [{test.c}, {test.d}]} : (!hw.struct<x: ui32, y: si8>, ui8) -> (ui8, !hw.struct<x: ui32, y: si8>)
    return
  }

  // A struct with a single member results in a 1:1 conversion, which the
  // upstream pattern would support, too
  // CHECK-LABEL: func.func @switch(
  func.func @switch(%s : !hw.struct<x: ui32>, %f : i2) {
    // CHECK: cf.switch
    // CHECK: ] {test.switch}
    cf.switch %f : i2, [
      default: ^bb1(%s : !hw.struct<x: ui32>)
    ] {test.switch}
  ^bb1(%arg : !hw.struct<x: ui32>):
    return
  }
}
