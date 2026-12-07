set(SM_ENCODING_RC "ASN" CACHE STRING "The RC SM encoding to use")
set_property(CACHE SM_ENCODING_RC PROPERTY STRINGS "PLAIN" "ASN" "FLATBUFFERS")
message(STATUS "Selected RC SM_ENCODING: ${SM_ENCODING_RC}")


if(SM_ENCODING_RC  STREQUAL "PLAIN")
  message(FATAL_ERROR "Not implemented PLAIN encoding")

elseif(SM_ENCODING_RC STREQUAL "ASN")
  add_executable(test_rc_sm
                      main.c 
                      ../../rnd/fill_rnd_data_rc.c
                      ../../../src/util/time_now_us.c
                      ../../../src/util/alg_ds/alg/defer.c
                      )

elseif(SM_ENCODING_RC STREQUAL "FLATBUFFERS")
  message(FATAL_ERROR "Not implemented FLATBUFFERS encoding")

endif()

target_compile_definitions(test_rc_sm PUBLIC ${SM_ENCODING_RC})
target_link_libraries(test_rc_sm PUBLIC rc_sm_static -pthread -lm)


enable_testing()
add_test(Unit_test_RC_v1_03 test_rc_sm)

add_executable(test_slice_trace test_slice_trace.c)
target_compile_options(test_slice_trace PRIVATE -UNDEBUG)
target_link_libraries(test_slice_trace PRIVATE rc_sm_static -pthread -lm)
add_test(Unit_test_RC_slice_trace test_slice_trace)

add_executable(test_ack_forward test_ack_forward.c
  ../../../src/ric/iApp/msg_handler_iapp.c
  ../../../src/util/byte_array.c
  ../../../src/util/alg_ds/alg/defer.c
  ../../../src/lib/ep/sctp_msg.c)
target_include_directories(test_ack_forward PRIVATE ../../../src)
target_compile_definitions(test_ack_forward PRIVATE ASN ${E2AP_VERSION} ${KPM_VERSION})
target_compile_options(test_ack_forward PRIVATE -UNDEBUG -ffunction-sections -fdata-sections)
target_link_options(test_ack_forward PRIVATE -Wl,--gc-sections)
target_link_libraries(test_ack_forward PRIVATE pthread)
add_test(Unit_test_ACK_outcome_forward test_ack_forward)
