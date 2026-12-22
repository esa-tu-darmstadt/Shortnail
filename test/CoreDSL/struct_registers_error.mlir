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

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct type must be non-empty}}
  coredsl.register local @EMPTY : !hw.struct<>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct type must be non-empty}}
  coredsl.register local @NESTED_EMPTY[4] : !hw.struct<x: ui32, e: !hw.struct<>>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct type must be non-empty and only contain}}
  coredsl.register local @SIGNLESS : !hw.struct<x: ui32, y: i32>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct types are only allowed for local registers}}
  coredsl.register core_x @X[32] : !hw.struct<x: ui16, y: ui16>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct types are only allowed for local registers}}
  coredsl.register core_pc @PC : !hw.struct<x: ui16, y: ui16>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{struct types are only allowed for local registers}}
  coredsl.register core_fp @F[32] : !hw.struct<x: ui16, y: ui16>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{initializers are only supported for integer registers}}
  coredsl.register local @INIT = 4 : !hw.struct<x: ui32>
}

// -----

coredsl.isax "" {
  // expected-error @+1 {{duplicate field name 'x'}}
  coredsl.register local @DUPLICATE : !hw.struct<x: ui32, x: si8>
}
