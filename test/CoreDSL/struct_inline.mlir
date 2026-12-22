// RUN: shortnail-opt %s -inline | FileCheck %s --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "FunctionsWithStructArgInline"
coredsl.isax "FunctionsWithStructArgInline" {
  coredsl.register local @RESULT : si65

  func.func private @multiply(%arg : !hw.struct<x: ui32, y: si32>) -> si65 {
    %0 = hw.struct_extract %arg["x"] : !hw.struct<x: ui32, y: si32>
    %1 = hw.struct_extract %arg["y"] : !hw.struct<x: ui32, y: si32>
    %2 = hwarith.mul %0, %1 : (ui32, si32) -> si64
    %3 = coredsl.cast %2 : si64 to si65
    return %3 : si65
  }

  // CHECK-LABEL: coredsl.instruction @StructLocalVals(
  // CHECK-SAME: %[[A:.*]] : ui16, %[[B:.*]] : ui16)
  coredsl.instruction @StructLocalVals(%a : ui16, %b : ui16) {
    // CHECK-DAG: %[[X:.*]] = coredsl.cast %[[A]] : ui16 to ui32
    // CHECK-DAG: %[[Y:.*]] = coredsl.cast %[[B]] : ui16 to si32
    // CHECK: %[[MUL:.*]] = hwarith.mul %[[X]], %[[Y]] : (ui32, si32) -> si64
    // CHECK: %[[CAST:.*]] = coredsl.cast %[[MUL]] : si64 to si65
    // CHECK: coredsl.set @RESULT = %[[CAST]] : si65
    %0 = coredsl.cast %a : ui16 to ui32
    %1 = coredsl.cast %b : ui16 to si32
    %2 = hw.struct_create (%0, %1) : !hw.struct<x: ui32, y: si32>
    %3 = func.call @multiply(%2) : (!hw.struct<x: ui32, y: si32>) -> si65
    coredsl.set @RESULT = %3 : si65
    coredsl.end
  }
}
