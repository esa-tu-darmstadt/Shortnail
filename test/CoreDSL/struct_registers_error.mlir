// RUN: shortnail-opt %s -split-input-file -verify-diagnostics

coredsl.isax "" {
  coredsl.register local @R[4] : !hw.struct<x: ui32, y: si8>
  func.func @singleAccessAsInteger() {
    // expected-error @+1 {{type mismatch}}
    %0 = coredsl.get @R[0] : ui40
    return
  }
}

// -----

coredsl.isax "" {
  coredsl.register local @R[4] : !hw.struct<x: ui32, y: si8>
  func.func @otherStruct(%v : !hw.struct<x: ui32, z: si8>) {
    // expected-error @+1 {{type mismatch}}
    coredsl.set @R[0] = %v : !hw.struct<x: ui32, z: si8>
    return
  }
}

// -----

coredsl.isax "" {
  coredsl.register local @R[4] : !hw.struct<x: ui32, y: si8>
  func.func @rangeAsStruct() {
    // expected-error @+1 {{type mismatch}}
    %0 = coredsl.get @R[1:0] : !hw.struct<x: ui32, y: si8>
    return
  }
}

// -----

coredsl.isax "" {
  coredsl.register local @R[4] : !hw.struct<x: ui32, y: si8>
  func.func @signedRange(%v : si80) {
    // expected-error @+1 {{type mismatch}}
    coredsl.set @R[1:0] = %v : si80
    return
  }
}
