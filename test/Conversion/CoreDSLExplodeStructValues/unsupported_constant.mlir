// RUN: shortnail-opt %s -coredsl-explode-struct-values -verify-diagnostics

coredsl.isax "UnsupportedConstant" {
  func.func @enum() {
    // expected-error @+1 {{failed to legalize operation 'hw.aggregate_constant'}}
    %0 = hw.aggregate_constant ["A"] : !hw.struct<e: !hw.enum<A, B>>
    return
  }
}
