// RUN: shortnail-opt %s -coredsl-explode-struct-values -verify-diagnostics

coredsl.isax "UnsupportedConstant" {
  func.func @enum() {
    // expected-error @+2 {{constant structs only support members that are integers, arrays or other structs}}
    // expected-error @+1 {{failed to legalize operation 'hw.aggregate_constant'}}
    %0 = hw.aggregate_constant [1 : ui8, "A"] : !hw.struct<x: ui8, e: !hw.enum<A, B>>
    return
  }
}
