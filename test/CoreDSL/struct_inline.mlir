// This tests whether function inlining works in combination with structs,
// because the inliner emits hw.constant ops with non-signless integer types
// when folding hw.struct_extract, which is invalid and needed to be corrected
// by a cleanup canonicalizer pattern in shortnail

// RUN: shortnail-opt %s -inline -canonicalize -cse | FileCheck %s

// CHECK-LABEL: coredsl.isax "FunctionsWithStructArgInline"
coredsl.isax "FunctionsWithStructArgInline" {
  coredsl.register local @RESULT : si65

  func.func @multiply(%arg : !hw.struct<x: ui32, y: si32>) -> si65 {
    %0 = hw.struct_extract %arg["x"] : !hw.struct<x: ui32, y: si32>
    %1 = hw.struct_extract %arg["y"] : !hw.struct<x: ui32, y: si32>
    %2 = hwarith.mul %0, %1 : (ui32, si32) -> si64
    %3 = coredsl.cast %2 : si64 to si65
    return %3 : si65
  }

  // CHECK-LABEL: coredsl.instruction @StructLocalVals
  coredsl.instruction @StructLocalVals("00000000000000000000000000000000") {
    // CHECK-NOT: hw.constant
    // CHECK-DAG: %[[X:.*]] = hwarith.constant 6 : ui32
    // CHECK-DAG: %[[Y:.*]] = hwarith.constant -7 : si32
    // CHECK: %[[MUL:.*]] = hwarith.mul %[[X]], %[[Y]] : (ui32, si32) -> si64
    // CHECK: %[[CAST:.*]] = coredsl.cast %[[MUL]] : si64 to si65
    // CHECK: coredsl.set @RESULT = %[[CAST]] : si65
    %0 = hwarith.constant 6 : ui32
    %1 = hwarith.constant -7 : si32
    %2 = hw.struct_create (%0, %1) : !hw.struct<x: ui32, y: si32>
    %3 = func.call @multiply(%2) : (!hw.struct<x: ui32, y: si32>) -> si65
    coredsl.set @RESULT = %3 : si65
    coredsl.end
  }
}
