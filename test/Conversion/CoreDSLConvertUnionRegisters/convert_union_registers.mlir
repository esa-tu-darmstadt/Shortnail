// RUN: shortnail-opt %s -coredsl-convert-union-registers | shortnail-opt | FileCheck %s
// TODO: add -canonicalize back later

coredsl.isax "UnionRegisters" {
  // No nested structs
  //coredsl.register local @SIMPLEST_UNION : !hw.union<x: si64, y: ui32> 
  coredsl.register local @TWO_STRUCTS : !hw.union<x: !hw.struct<x: si64, y: ui32>, y: !hw.struct<a: ui16, b: ui32, c: ui16, d: si16, e: si16>>
  coredsl.register local @THREE_STRUCTS : !hw.union<s1: !hw.struct<x: si32, y: ui64>, s2: !hw.struct<a: si64, b: ui16, c: si16>, s3: !hw.struct<a: ui64, b: ui64>>
  coredsl.register local @STRUCT_WITH_UNION : !hw.struct<union: !hw.union<s1: !hw.struct<x: si64, y: ui32>, s2: !hw.struct<a: ui16, b: ui16, c: ui16>>, int: ui64>
  coredsl.register local @INT_UNION : !hw.union<a: ui32, b: si64>

  coredsl.instruction @StructRegDirectStore {lil.enc_immediates = [[["%TREENAIL_WAS_HERE_imm_11_0", 11, 0, 0, "imm"]], [["%TREENAIL_WAS_HERE_rs1_4_0", 4, 0, 0, "rs1"]], [["%TREENAIL_WAS_HERE_rd_4_0", 4, 0, 0, "rd"]]]} (%TREENAIL_WAS_HERE_imm_11_0 : ui12, %TREENAIL_WAS_HERE_rs1_4_0 : ui5, "010", %TREENAIL_WAS_HERE_rd_4_0 : ui5, "0000011") {
    %0 = coredsl.get @TWO_STRUCTS : !hw.union<x: !hw.struct<x: si64, y: ui32>, y: !hw.struct<a: ui16, b: ui32, c: ui16, d: si16, e: si16>>
    %1 = coredsl.get @THREE_STRUCTS : !hw.union<s1: !hw.struct<x: si32, y: ui64>, s2: !hw.struct<a: si64, b: ui16, c: si16>, s3: !hw.struct<a: ui64, b: ui64>> 
    %2 = coredsl.get @STRUCT_WITH_UNION : !hw.struct<union: !hw.union<s1: !hw.struct<x: si64, y: ui32>, s2: !hw.struct<a: ui16, b: ui16, c: ui16>>, int: ui64>
    coredsl.end
  }
}

// CHECK-LABEL:   coredsl.isax "UnionRegisters" {
// CHECK: coredsl.register local @TWO_STRUCTS  : !hw.struct<x_0_16__a: ui16, x_16_48__b: ui32, x_48_64__c: ui16, y_0_16__d: ui16, y_16_32__e: ui16>
// CHECK: coredsl.register local @THREE_STRUCTS  : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: coredsl.register local @STRUCT_WITH_UNION  : !hw.struct<union: !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>, int: ui64>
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
// CHECK: %7 = coredsl.get @THREE_STRUCTS : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %x__a_0_32__a_0_32 = hw.struct_extract %7["x__a_0_32__a_0_32"] : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %y_0_32__a_32_64__a_32_64 = hw.struct_extract %7["y_0_32__a_32_64__a_32_64"] : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %8 = coredsl.concat %x__a_0_32__a_0_32, %y_0_32__a_32_64__a_32_64 : ui32, ui32
// CHECK: %y_32_48__b__b_0_16 = hw.struct_extract %7["y_32_48__b__b_0_16"] : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %y_48_64__c__b_16_32 = hw.struct_extract %7["y_48_64__c__b_16_32"] : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %b_32_64 = hw.struct_extract %7["b_32_64"] : !hw.struct<x__a_0_32__a_0_32: ui32, y_0_32__a_32_64__a_32_64: ui32, y_32_48__b__b_0_16: ui16, y_48_64__c__b_16_32: ui16, b_32_64: ui32>
// CHECK: %9 = coredsl.concat %y_32_48__b__b_0_16, %y_48_64__c__b_16_32 : ui16, ui16
// CHECK: %10 = coredsl.concat %9, %b_32_64 : ui32, ui32
// CHECK: %11 = hw.struct_create (%8, %10) : !hw.struct<a: ui64, b: ui64>
// CHECK: %12 = hw.union_create "s3", %11 : !hw.union<s1: !hw.struct<x: si32, y: ui64>, s2: !hw.struct<a: si64, b: ui16, c: si16>, s3: !hw.struct<a: ui64, b: ui64>>
// CHECK: %13 = coredsl.get @STRUCT_WITH_UNION : !hw.struct<union: !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>, int: ui64>
// CHECK: %union = hw.struct_extract %13["union"] : !hw.struct<union: !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>, int: ui64>
// CHECK: %x_0_16__a_0 = hw.struct_extract %union["x_0_16__a"] : !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>
// CHECK: %x_16_32__b = hw.struct_extract %union["x_16_32__b"] : !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>
// CHECK: %x_32_48__c = hw.struct_extract %union["x_32_48__c"] : !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>
// CHECK: %x_48_64 = hw.struct_extract %union["x_48_64"] : !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>
// CHECK: %14 = coredsl.concat %x_0_16__a_0, %x_16_32__b : ui16, ui16
// CHECK: %15 = coredsl.concat %14, %x_32_48__c : ui32, ui16
// CHECK: %16 = coredsl.concat %15, %x_48_64 : ui48, ui16
// CHECK: %17 = coredsl.cast %16 : ui64 to si64
// CHECK: %y = hw.struct_extract %union["y"] : !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>
// CHECK: %18 = hw.struct_create (%17, %y) : !hw.struct<x: si64, y: ui32>
// CHECK: %19 = hw.union_create "s1", %18 : !hw.union<s1: !hw.struct<x: si64, y: ui32>, s2: !hw.struct<a: ui16, b: ui16, c: ui16>>
// CHECK: %int = hw.struct_extract %13["int"] : !hw.struct<union: !hw.struct<x_0_16__a: ui16, x_16_32__b: ui16, x_32_48__c: ui16, x_48_64: ui16, y: ui32>, int: ui64>
// CHECK: %20 = hw.struct_create (%19, %int) : !hw.struct<union: !hw.union<s1: !hw.struct<x: si64, y: ui32>, s2: !hw.struct<a: ui16, b: ui16, c: ui16>>, int: ui64>


