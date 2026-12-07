#ifndef RC_SLICE_TRACE_H
#define RC_SLICE_TRACE_H

#include "ie/rc_data_ie.h"
#include <string.h>
#include <time.h>

/* Private research Action 6 audit parameters; not standardized RAN parameters. */
enum { RC_TRACE_ID = 65000, RC_TRACE_APPLIED = 65001,
       RC_TRACE_T4 = 65002, RC_TRACE_T4_WALL = 65003 };

typedef struct {
  char control_id[33];
  int64_t t3_ns, t3_wall_ns, t4_ns, t4_wall_ns;
  bool ack_received, outcome_present, applied;
} rc_slice_trace_t;

static inline int64_t rc_trace_now(clockid_t clock)
{
  struct timespec ts;
  if (clock_gettime(clock, &ts) != 0) abort();
  return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static inline bool rc_trace_copy_id(ran_parameter_value_t const *v, char id[33])
{
  if (!v || v->type != OCTET_STRING_RAN_PARAMETER_VALUE || v->octet_str_ran.len != 32)
    return false;
  for (size_t i = 0; i < 32; ++i) {
    char c = v->octet_str_ran.buf[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  memcpy(id, v->octet_str_ran.buf, 32);
  id[32] = 0;
  return true;
}

static inline bool rc_trace_request_id(rc_ctrl_req_data_t const *ctrl, char id[33])
{
  if (ctrl->hdr.format != FORMAT_1_E2SM_RC_CTRL_HDR ||
      ctrl->hdr.frmt_1.ric_style_type != 2 || ctrl->hdr.frmt_1.ctrl_act_id != 6 ||
      ctrl->msg.format != FORMAT_1_E2SM_RC_CTRL_MSG || ctrl->msg.frmt_1.sz_ran_param != 2)
    return false;
  seq_ran_param_t const *p = &ctrl->msg.frmt_1.ran_param[1];
  return p->ran_param_id == RC_TRACE_ID &&
         p->ran_param_val.type == ELEMENT_KEY_FLAG_FALSE_RAN_PARAMETER_VAL_TYPE &&
         rc_trace_copy_id(p->ran_param_val.flag_false, id);
}

static inline e2sm_rc_ctrl_out_t rc_trace_outcome(char const *id, bool applied,
                                                int64_t ns, int64_t wall)
{
  e2sm_rc_ctrl_out_t out = {.format = FORMAT_1_E2SM_RC_CTRL_OUT};
  out.frmt_1.sz_seq_ran_param_2 = 4;
  out.frmt_1.ran_param = (seq_ran_param_2_t *)calloc(4, sizeof(*out.frmt_1.ran_param));
  if (!out.frmt_1.ran_param) abort();
  seq_ran_param_2_t *p = out.frmt_1.ran_param;
  p[0].ran_param_id = RC_TRACE_ID;
  p[0].ran_param_value.type = OCTET_STRING_RAN_PARAMETER_VALUE;
  p[0].ran_param_value.octet_str_ran = cp_str_to_ba(id);
  int64_t vals[] = {applied, ns, wall};
  for (size_t i = 1; i < 4; ++i) {
    p[i].ran_param_id = RC_TRACE_APPLIED + i - 1;
    p[i].ran_param_value.type = INTEGER_RAN_PARAMETER_VALUE;
    p[i].ran_param_value.int_ran = vals[i - 1];
  }
  return out;
}

static inline bool rc_trace_read_outcome(e2sm_rc_ctrl_out_t const *out, rc_slice_trace_t *trace)
{
  if (out->format != FORMAT_1_E2SM_RC_CTRL_OUT || out->frmt_1.sz_seq_ran_param_2 != 4)
    return false;
  seq_ran_param_2_t const *p = out->frmt_1.ran_param;
  char id[33] = {0};
  if (p[0].ran_param_id != RC_TRACE_ID || !rc_trace_copy_id(&p[0].ran_param_value, id) ||
      strcmp(id, trace->control_id)) return false;
  for (size_t i = 1; i < 4; ++i)
    if (p[i].ran_param_id != RC_TRACE_APPLIED + i - 1 ||
        p[i].ran_param_value.type != INTEGER_RAN_PARAMETER_VALUE) return false;
  int64_t applied = p[1].ran_param_value.int_ran;
  if (applied != 0 && applied != 1) return false;
  trace->outcome_present = true;
  trace->applied = applied == 1;
  trace->t4_ns = p[2].ran_param_value.int_ran;
  trace->t4_wall_ns = p[3].ran_param_value.int_ran;
  return !trace->applied || (trace->t4_ns > 0 && trace->t4_wall_ns > 0);
}
#endif
