/*
 * Compile-time settings of PJSIP for the pjsua2 wheel of voice-agent.
 * `wheel_build.sh` copies the file over pjlib/include/pj/config_site.h.
 * Python cannot change any of these settings at run time.
 */

/* The daemon places calls, and never accepts a call. Without a listener, the
 * daemon has no open TCP port. */
#define PJSIP_TCP_TRANSPORT_DONT_CREATE_LISTENER 1

/* PJSIP closes a TCP connection that carries no transaction for this many
 * seconds. The trunk sends the BYE of a call over the connection that the
 * INVITE of the call opened, so the connection must outlast the call. The
 * daemon closes the connection after the last call. */
#define PJSIP_TRANSPORT_IDLE_TIME 86400

/* The length of a keypad event. PJSIP moves the RTP timestamp forward by this
 * length after each event, also when the caller asked for another length. */
#define PJMEDIA_DTMF_DURATION_MSEC 100

/* Each call takes two UDP sockets out of the 64 that an ioqueue holds. */
#define PJSUA_MAX_CALLS 16

/* The RTP payload type that the offer gives to keypad events. */
#define PJMEDIA_RTP_PT_TELEPHONE_EVENTS 101
