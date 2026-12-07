#include "../../../src/ric/iApp/msg_handler_iapp.h"
#include <assert.h>
#include <stdio.h>

static byte_array_t outcome;
static int encoded;

xapp_ric_id_xpct_t find_xapp_map_ric_id(map_ric_id_t *map, uint16_t id)
{
  (void)map;
  assert(id == 100);
  xapp_ric_id_xpct_t result = {.has_value = true};
  result.xapp_ric_id.ric_id.ric_req_id = 42;
  result.xapp_ric_id.ric_id.ran_func_id = 3;
  return result;
}

void rm_map_ric_id(map_ric_id_t *map, xapp_ric_id_t const *id)
{ (void)map; (void)id; }

sctp_info_t find_map_xapps_sad(map_xapps_sockaddr_t *map, uint16_t id)
{ (void)map; (void)id; return (sctp_info_t){0}; }

byte_array_t e2ap_msg_enc_iapp(e2ap_iapp_t *ap, const e2ap_msg_t *msg)
{
  (void)ap;
  const ric_control_acknowledge_t *ack = &msg->u_msgs.ric_ctrl_ack;
  assert(ack->ric_id.ric_req_id == 42);
  if (outcome.len) {
    assert(ack->control_outcome != NULL);
    assert(ack->control_outcome != &outcome);
    assert(ack->control_outcome->buf != outcome.buf);
    assert(eq_byte_array(ack->control_outcome, &outcome));
  } else {
    assert(ack->control_outcome == NULL);
  }
  ++encoded;
  return (byte_array_t){0};
}

void e2ap_msg_free_iapp(e2ap_iapp_t *ap, e2ap_msg_t *msg)
{
  (void)ap;
  byte_array_t *ba = msg->u_msgs.ric_ctrl_ack.control_outcome;
  if (ba) { free_byte_array(*ba); free(ba); }
}

void e2ap_send_sctp_msg_iapp(e2ap_ep_iapp_t const *ep, sctp_msg_t *msg)
{ (void)ep; (void)msg; }

int main(void)
{
  e42_iapp_t iapp = {0};
  for (int present = 0; present < 2; ++present) {
    e2ap_msg_t msg = {.type = RIC_CONTROL_ACKNOWLEDGE};
    msg.u_msgs.ric_ctrl_ack.ric_id.ric_req_id = 100;
    msg.u_msgs.ric_ctrl_ack.ric_id.ran_func_id = 3;
    if (present) {
      outcome = cp_str_to_ba("control-id-and-t4");
      msg.u_msgs.ric_ctrl_ack.control_outcome = &outcome;
    }
    e2ap_handle_e42_ric_control_ack_iapp(&iapp, &msg);
    if (present) {
      assert(!memcmp(outcome.buf, "control-id-and-t4", outcome.len));
      free_byte_array(outcome);
    }
  }
  assert(encoded == 2);
  puts("ACK outcome forwarding: PASS");
}
