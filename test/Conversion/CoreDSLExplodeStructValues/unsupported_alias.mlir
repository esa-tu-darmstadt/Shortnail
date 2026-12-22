// RUN: shortnail-opt %s -coredsl-explode-struct-values -split-input-file -verify-diagnostics

coredsl.isax "UnsupportedAliasOperand" {
  func.func @extract(%s : !hw.typealias<@scope::@T, !hw.struct<x: ui32, y: si8>>) -> si8 {
    // expected-error @+2 {{type aliases of structs are not supported}}
    // expected-error @+1 {{failed to legalize operation 'hw.struct_extract'}}
    %0 = hw.struct_extract %s["y"] : !hw.typealias<@scope::@T, !hw.struct<x: ui32, y: si8>>
    return %0 : si8
  }
}

// -----

coredsl.isax "UnsupportedAliasResult" {
  func.func @create(%x : ui32, %y : si8) {
    // expected-error @+2 {{type aliases of structs are not supported}}
    // expected-error @+1 {{failed to legalize operation 'hw.struct_create'}}
    %0 = hw.struct_create (%x, %y) : !hw.typealias<@scope::@T, !hw.struct<x: ui32, y: si8>>
    return
  }
}
