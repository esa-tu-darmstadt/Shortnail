// RUN: shortnail-opt %s -coredsl-convert-union-registers | shortnail-opt | FileCheck %s
// TODO: add -canonicalize back later

coredsl.isax "UnionRegisters" {
  // No nested structs
  //coredsl.register local @SIMPLEST_UNION : !hw.union<x: si64, y: ui32> 
  // expected type: !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
  coredsl.register local @TWO_STRUCTS : !hw.union<x: !hw.struct<x: si64, y: ui32>, y: !hw.struct<a: ui16, b: ui32, c: ui16, d: si16, e: si16>>
  // expected type: !hw.struct<>
  //coredsl.register local @THREE_STRUCTS : !hw.union<s1: !hw.struct<x: si32, y: ui64>, s2: !hw.struct<a: si64, b: ui16, c: si16>, s3: !hw.struct<a: ui64, b: ui64>>

  coredsl.instruction @StructRegDirectStore {lil.enc_immediates = [[["%TREENAIL_WAS_HERE_imm_11_0", 11, 0, 0, "imm"]], [["%TREENAIL_WAS_HERE_rs1_4_0", 4, 0, 0, "rs1"]], [["%TREENAIL_WAS_HERE_rd_4_0", 4, 0, 0, "rd"]]]} (%TREENAIL_WAS_HERE_imm_11_0 : ui12, %TREENAIL_WAS_HERE_rs1_4_0 : ui5, "010", %TREENAIL_WAS_HERE_rd_4_0 : ui5, "0000011") {
    %0 = coredsl.get @TWO_STRUCTS : !hw.union<x: !hw.struct<x: si64, y: ui32>, y: !hw.struct<a: ui16, b: ui32, c: ui16, d: si16, e: si16>> 
    coredsl.end
  }
}

// CHECK-LABEL:   coredsl.isax "UnionRegisters" {
// CHECK: %0 = coredsl.get @TWO_STRUCTS : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %x_0_16__a = hw.struct_extract %0["x_0_16__a"] : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %x_16_48__b = hw.struct_extract %0["x_16_48__b"] : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %x_48_64__c = hw.struct_extract %0["x_48_64__c"] : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %1 = coredsl.concat %x_0_16__a, %x_16_48__b : ui16, ui32
// CHECK: %2 = coredsl.concat %1, %x_48_64__c : ui48, ui16
// CHECK: %3 = coredsl.cast %2 : ui64 to si64
// CHECK: %y_0_16__d = hw.struct_extract %0["y_0_16__d"] : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %y_16_32__e = hw.struct_extract %0["y_16_32__e"] : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: %4 = coredsl.concat %y_0_16__d, %y_16_32__e : ui16, ui16
// CHECK: %5 = hw.struct_create (%3, %4) : !hw.struct<x: si64, y: ui32>
// CHECK: %6 = hw.union_create "x", %5 : !hw.union<x: !hw.struct<x: si64, y: ui32>, y: !hw.struct<a: ui16, b: ui32, c: ui16, d: si16, e: si16>>

