// RUN: shortnail-opt %s -coredsl-explode-struct-values -verify-diagnostics

coredsl.isax "UnsupportedAlias" {
  func.func @alias(%s : !hw.typealias<@scope::@T, !hw.struct<x: ui32, y: si8>>) -> si8 {
    // expected-error @+2 {{type aliases of structs are not supported}}
    // expected-error @+1 {{failed to legalize operation 'hw.struct_extract'}}
    %0 = hw.struct_extract %s["y"] : !hw.typealias<@scope::@T, !hw.struct<x: ui32, y: si8>>
    return %0 : si8
  }
}
