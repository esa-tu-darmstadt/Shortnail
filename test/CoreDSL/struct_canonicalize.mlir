// RUN: shortnail-opt %s -canonicalize | FileCheck %s

// The index only becomes constant after the loop-carried struct was folded, so
// the canonicalization of coredsl.get runs while the index is still defined by
// a hw.constant. This must not crash.
// CHECK-LABEL: coredsl.isax "ConstantStructMemberAsIndex"
coredsl.isax "ConstantStructMemberAsIndex" {
  coredsl.register local @R[4] : ui32
  coredsl.register local @O : ui32

  // CHECK-LABEL: func.func @loopCarriedStruct
  func.func @loopCarriedStruct(%lb : index, %ub : index, %step : index) {
    // CHECK-NOT: hw.constant
    // CHECK: %[[IDX:.*]] = hwarith.constant 1 : ui2
    // CHECK: coredsl.get @R[%[[IDX]] : ui2] : ui32
    %true = arith.constant true
    %0 = hwarith.constant 1 : ui2
    %1 = hwarith.constant -7 : si32
    %2 = hw.struct_create (%0, %1) : !hw.struct<x: ui2, y: si32>
    %3 = scf.for %i = %lb to %ub step %step iter_args(%s = %2) -> !hw.struct<x: ui2, y: si32> {
      %4 = hw.struct_extract %s["x"] : !hw.struct<x: ui2, y: si32>
      %5 = coredsl.get @R[%4 : ui2] : ui32
      coredsl.set @O = %5 : ui32
      %6 = scf.if %true -> !hw.struct<x: ui2, y: si32> {
        scf.yield %s : !hw.struct<x: ui2, y: si32>
      } else {
        scf.yield %2 : !hw.struct<x: ui2, y: si32>
      }
      scf.yield %6 : !hw.struct<x: ui2, y: si32>
    }
    return
  }

  coredsl.register local const @LUT[4] = [1, 2, 3, 4] : ui32

  // The access is replaced by the initial value of the register
  // CHECK-LABEL: func.func @loopCarriedConstRegisterIndex
  func.func @loopCarriedConstRegisterIndex(%lb : index, %ub : index, %step : index) {
    // CHECK-NOT: hw.constant
    // CHECK: %[[VAL:.*]] = hwarith.constant 2 : ui32
    // CHECK-NOT: coredsl.get
    // CHECK: coredsl.set @O = %[[VAL]] : ui32
    %0 = hwarith.constant 1 : ui2
    %1 = hwarith.constant -7 : si32
    %2 = hw.struct_create (%0, %1) : !hw.struct<x: ui2, y: si32>
    %3 = scf.for %i = %lb to %ub step %step iter_args(%s = %2) -> !hw.struct<x: ui2, y: si32> {
      %4 = hw.struct_extract %s["x"] : !hw.struct<x: ui2, y: si32>
      %5 = coredsl.get @LUT[%4 : ui2] : ui32
      coredsl.set @O = %5 : ui32
      %x, %y = hw.struct_explode %s : !hw.struct<x: ui2, y: si32>
      %6 = hw.struct_create (%x, %y) : !hw.struct<x: ui2, y: si32>
      scf.yield %6 : !hw.struct<x: ui2, y: si32>
    }
    return
  }

  // Folding the hw.struct_explode creates multiple constants at once
  // CHECK-LABEL: func.func @explodeConstantStruct
  func.func @explodeConstantStruct() -> (ui2, si8, si8) {
    // CHECK-NOT: hw.
    // CHECK-DAG: %[[X:.*]] = hwarith.constant 2 : ui2
    // CHECK-DAG: %[[Y:.*]] = hwarith.constant -128 : si8
    // CHECK-DAG: %[[Z:.*]] = hwarith.constant 3 : si8
    // CHECK: return %[[X]], %[[Y]], %[[Z]] : ui2, si8, si8
    %0 = hwarith.constant 2 : ui2
    %1 = hwarith.constant -128 : si8
    %2 = hwarith.constant 3 : si8
    %3 = hw.struct_create (%0, %1, %2) : !hw.struct<x: ui2, y: si8, z: si8>
    %x, %y, %z = hw.struct_explode %3 : !hw.struct<x: ui2, y: si8, z: si8>
    return %x, %y, %z : ui2, si8, si8
  }
}
