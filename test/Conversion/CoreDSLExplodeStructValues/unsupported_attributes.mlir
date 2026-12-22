// RUN: shortnail-opt %s -coredsl-explode-struct-values -verify-diagnostics

coredsl.isax "UnsupportedAttributes" {
  func.func private @decl(!hw.struct<x: ui32, y: si8>, ui8)

  func.func @wrongCount(%s : !hw.struct<x: ui32, y: si8>, %v : ui8) {
    // expected-error @+1 {{failed to legalize operation 'func.call'}}
    "func.call"(%s, %v) {callee = @decl, arg_attrs = [{test.a}]} : (!hw.struct<x: ui32, y: si8>, ui8) -> ()
    return
  }
}
