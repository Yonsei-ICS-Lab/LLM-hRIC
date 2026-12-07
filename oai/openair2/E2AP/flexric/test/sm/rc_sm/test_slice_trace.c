#include "../../../src/sm/rc_sm/rc_slice_trace.h"
#include "../../../src/sm/rc_sm/enc/rc_enc_asn.h"
#include "../../../src/sm/rc_sm/dec/rc_dec_asn.h"
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char const *id = "0123456789abcdef0123456789abcdef";
  ran_parameter_value_t values[2] = {
    {.type = INTEGER_RAN_PARAMETER_VALUE, .int_ran = 1},
    {.type = OCTET_STRING_RAN_PARAMETER_VALUE},
  };
  values[1].octet_str_ran = cp_str_to_ba(id);
  seq_ran_param_t params[2] = {0};
  for (int i = 0; i < 2; ++i) {
    params[i].ran_param_id = i ? RC_TRACE_ID : 1;
    params[i].ran_param_val.type = ELEMENT_KEY_FLAG_FALSE_RAN_PARAMETER_VAL_TYPE;
    params[i].ran_param_val.flag_false = &values[i];
  }
  e2sm_rc_ctrl_msg_t message = {.format = FORMAT_1_E2SM_RC_CTRL_MSG};
  message.frmt_1.sz_ran_param = 2;
  message.frmt_1.ran_param = params;
  byte_array_t request = rc_enc_ctrl_msg_asn(&message);
  rc_ctrl_req_data_t ctrl = {0};
  ctrl.hdr.format = FORMAT_1_E2SM_RC_CTRL_HDR;
  ctrl.hdr.frmt_1.ric_style_type = 2;
  ctrl.hdr.frmt_1.ctrl_act_id = 6;
  ctrl.msg = rc_dec_ctrl_msg_asn(request.len, request.buf);
  char decoded_id[33] = {0};
  assert(rc_trace_request_id(&ctrl, decoded_id));
  assert(!strcmp(decoded_id, id));
  ctrl.hdr.frmt_1.ctrl_act_id = 2;
  assert(!rc_trace_request_id(&ctrl, decoded_id));
  free_e2sm_rc_ctrl_msg(&ctrl.msg);
  free_byte_array(request);
  free_byte_array(values[1].octet_str_ran);
  for (int applied = 0; applied <= 1; ++applied) {
    int64_t mono = applied ? 1234567890123456LL : 0;
    int64_t wall = applied ? 1790000000123456789LL : 0;
    e2sm_rc_ctrl_out_t out = rc_trace_outcome(id, applied, mono, wall);
    byte_array_t wire = rc_enc_ctrl_out_asn(&out);
    e2sm_rc_ctrl_out_t decoded = rc_dec_ctrl_out_asn(wire.len, wire.buf);
    rc_slice_trace_t trace = {0};
    strcpy(trace.control_id, id);
    assert(rc_trace_read_outcome(&decoded, &trace));
    assert(trace.outcome_present && trace.applied == (bool)applied);
    assert(trace.t4_ns == mono && trace.t4_wall_ns == wall);
    trace.control_id[0] = 'f';
    assert(!rc_trace_read_outcome(&decoded, &trace));
    free_e2sm_rc_ctrl_out(&decoded);
    free_e2sm_rc_ctrl_out(&out);
    free_byte_array(wire);
  }
  puts("slice trace ASN.1 round-trip: PASS");
  return 0;
}
