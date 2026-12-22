// RUN: shortnail-opt %s -canonicalize | FileCheck %s --implicit-check-not=arith.extui

// The upstream canonicalization converts the selection between 1 and 0 to
// arith.extui, which does not support the integer types of CoreDSL

// CHECK-LABEL: coredsl.isax "Select"
coredsl.isax "Select" {
  // CHECK-LABEL: func.func @oneOrZero(
  // CHECK-SAME: %[[C:.*]]: i1)
  func.func @oneOrZero(%c : i1) -> ui32 {
    // CHECK-NEXT: %[[BIT:.*]] = hwarith.cast %[[C]] : (i1) -> ui1
    // CHECK-NEXT: %[[RES:.*]] = coredsl.cast %[[BIT]] : ui1 to ui32
    // CHECK-NEXT: return %[[RES]] : ui32
    %one = hwarith.constant 1 : ui32
    %zero = hwarith.constant 0 : ui32
    %0 = arith.select %c, %one, %zero : ui32
    return %0 : ui32
  }

  // CHECK-LABEL: func.func @zeroOrOne(
  // CHECK-SAME: %[[C:.*]]: i1)
  func.func @zeroOrOne(%c : i1) -> si8 {
    // CHECK-NEXT: %[[ONE:.*]] = hwarith.constant 1 : ui1
    // CHECK-NEXT: %[[BIT:.*]] = hwarith.cast %[[C]] : (i1) -> ui1
    // CHECK-NEXT: %[[INV:.*]] = coredsl.xor %[[BIT]], %[[ONE]] : ui1, ui1
    // CHECK-NEXT: %[[RES:.*]] = coredsl.cast %[[INV]] : ui1 to si8
    // CHECK-NEXT: return %[[RES]] : si8
    %one = hwarith.constant 1 : si8
    %zero = hwarith.constant 0 : si8
    %0 = arith.select %c, %zero, %one : si8
    return %0 : si8
  }

  // The canonicalization of scf.if creates an arith.select
  // CHECK-LABEL: func.func @if(
  // CHECK-SAME: %[[C:.*]]: i1)
  func.func @if(%c : i1) -> ui32 {
    // CHECK-NEXT: %[[BIT:.*]] = hwarith.cast %[[C]] : (i1) -> ui1
    // CHECK-NEXT: %[[RES:.*]] = coredsl.cast %[[BIT]] : ui1 to ui32
    // CHECK-NEXT: return %[[RES]] : ui32
    %one = hwarith.constant 1 : ui32
    %zero = hwarith.constant 0 : ui32
    %0 = scf.if %c -> ui32 {
      scf.yield %one : ui32
    } else {
      scf.yield %zero : ui32
    }
    return %0 : ui32
  }

  // CHECK-LABEL: func.func @unchanged(
  // CHECK-SAME: %[[C:.*]]: i1)
  func.func @unchanged(%c : i1) -> (ui1, ui32) {
    // CHECK-COUNT-2: arith.select %[[C]]
    %one = hwarith.constant 1 : ui1
    %zero = hwarith.constant 0 : ui1
    %0 = arith.select %c, %one, %zero : ui1
    %two = hwarith.constant 2 : ui32
    %zero32 = hwarith.constant 0 : ui32
    %1 = arith.select %c, %two, %zero32 : ui32
    return %0, %1 : ui1, ui32
  }
}
