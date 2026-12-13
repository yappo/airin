#include "CWebTransport.h"
#include <arpa/inet.h>
#include <curl/curl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

// Restrict both A and AAAA to the public internet. Be conservative for the
// special-purpose registries, IPv4 embedding, tunnels and documentation ranges.
static bool is_public(const struct sockaddr *sa) {
    if (sa->sa_family == AF_INET) {
        const uint8_t *b = (const uint8_t *)&((const struct sockaddr_in *)sa)->sin_addr;
        if (!b[0] || b[0] == 10 || b[0] == 127 || b[0] >= 224) return false;
        if (b[0] == 100 && b[1] >= 64 && b[1] <= 127) return false;
        if (b[0] == 169 && b[1] == 254) return false;
        if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return false;
        if (b[0] == 192 && b[1] == 168) return false;
        if (b[0] == 198 && (b[1] == 18 || b[1] == 19)) return false;
        static const uint8_t reserved[][3] = {
            {192,0,0}, {192,0,2}, {192,31,196}, {192,52,193}, {192,88,99},
            {192,175,48}, {198,51,100}, {203,0,113}
        };
        for (size_t i = 0; i < sizeof(reserved)/sizeof(reserved[0]); i++)
            if (!memcmp(b, reserved[i], 3)) return false;
        return true;
    }
    if (sa->sa_family != AF_INET6) return false;
    const struct sockaddr_in6 *v6 = (const struct sockaddr_in6 *)sa;
    const uint8_t *b = v6->sin6_addr.s6_addr;
    // Allow unscoped 2000::/3, excluding 2002::/16, 2001::/23,
    // 2001:db8::/32, 3fff::/20 and 2620:4f:8000::/48.
    return !v6->sin6_scope_id && (b[0] & 0xe0) == 0x20 &&
        !(b[0] == 0x20 && (b[1] == 2 || (b[1] == 1 && (b[2] < 2 || (b[2] == 0xd && b[3] == 0xb8))))) &&
        !(b[0] == 0x3f && b[1] == 0xff && !(b[2] & 0xf0)) &&
        !(b[0] == 0x26 && b[1] == 0x20 && b[2] == 0 && b[3] == 0x4f && b[4] == 0x80 && b[5] == 0);
}

bool web_public_address(const char *literal) {
    struct sockaddr_in v4 = {.sin_family = AF_INET};
    struct sockaddr_in6 v6 = {.sin6_family = AF_INET6};
    if (inet_pton(AF_INET, literal, &v4.sin_addr) == 1) return is_public((const struct sockaddr *)&v4);
    return inet_pton(AF_INET6, literal, &v6.sin6_addr) == 1 && is_public((const struct sockaddr *)&v6);
}

static bool same_address(const struct sockaddr *a, const struct sockaddr *b) {
    if (!a || !b || a->sa_family != b->sa_family) return false;
    if (a->sa_family == AF_INET)
        return ((const struct sockaddr_in *)a)->sin_addr.s_addr == ((const struct sockaddr_in *)b)->sin_addr.s_addr;
    return a->sa_family == AF_INET6 &&
        !memcmp(&((const struct sockaddr_in6 *)a)->sin6_addr, &((const struct sockaddr_in6 *)b)->sin6_addr, 16);
}

struct Transfer {
    struct addrinfo *peers;
    void *context;
    WebReceive receive;
    WebStopped stopped;
};

static curl_socket_t open_socket(void *opaque, curlsocktype purpose, struct curl_sockaddr *address) {
    struct Transfer *t = opaque;
    const struct sockaddr *sa = &address->addr;
    if (purpose != CURLSOCKTYPE_IPCXN || t->stopped(t->context) || !is_public(sa)) return CURL_SOCKET_BAD;
    in_port_t port = sa->sa_family == AF_INET ? ((const struct sockaddr_in *)sa)->sin_port :
                                                  ((const struct sockaddr_in6 *)sa)->sin6_port;
    if (ntohs(port) != 443) return CURL_SOCKET_BAD;
    for (struct addrinfo *a = t->peers; a; a = a->ai_next) {
        if (same_address(sa, a->ai_addr))
            return socket(address->family, address->socktype, address->protocol);
    }
    return CURL_SOCKET_BAD;
}

static size_t write_body(char *data, size_t size, size_t n, void *opaque) {
    struct Transfer *t = opaque;
    return t->receive(t->context, (unsigned char *)data, size*n, false) ? size*n : 0;
}

static size_t write_header(char *data, size_t size, size_t n, void *opaque) {
    struct Transfer *t = opaque;
    return t->receive(t->context, (unsigned char *)data, size*n, true) ? size*n : 0;
}

static int progress(void *opaque, curl_off_t a, curl_off_t b, curl_off_t c, curl_off_t d) {
    struct Transfer *t = opaque;
    return t->stopped(t->context);
}

static pthread_once_t once = PTHREAD_ONCE_INIT;
static CURLcode ready;
static void start_curl(void) { ready = curl_global_init(CURL_GLOBAL_DEFAULT); }

long web_request(const char *url, const char *hostname, const char *accept, const char *json,
                 const char *session, long milliseconds, void *context,
                 WebReceive receive, WebStopped stopped) {
    pthread_once(&once, start_curl);
    if (ready != CURLE_OK || milliseconds <= 0) return WEB_FAILED;
    struct Transfer t = {.context = context, .receive = receive, .stopped = stopped};
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_protocol = IPPROTO_TCP};
    if (stopped(context)) return WEB_STOPPED;
    // Resolve the absolute DNS name only, never a LAN search suffix.
    char fqdn[256];
    if (strlen(hostname) > 253) return WEB_FORBIDDEN;
    snprintf(fqdn, sizeof(fqdn), "%s.", hostname);
    if (getaddrinfo(fqdn, "443", &hints, &t.peers)) return WEB_FAILED;
    CURL *easy = NULL;
    struct curl_slist *headers = NULL, *pinned = NULL;
    struct ifaddrs *local = NULL;
    long result = WEB_FAILED;
    char resolve[4096];
    size_t used = snprintf(resolve, sizeof(resolve), "%s:443:", hostname);
    if (!t.peers || getifaddrs(&local)) goto cleanup;
    for (struct addrinfo *a = t.peers; a; a = a->ai_next) {
        if (!is_public(a->ai_addr)) { result = WEB_FORBIDDEN; goto cleanup; }
        for (struct ifaddrs *s = local; s; s = s->ifa_next) {
            if (same_address(a->ai_addr, s->ifa_addr)) { result = WEB_FORBIDDEN; goto cleanup; }
        }
        char ip[NI_MAXHOST];
        if (getnameinfo(a->ai_addr, a->ai_addrlen, ip, sizeof(ip), NULL, 0, NI_NUMERICHOST)) goto cleanup;
        const char *format = a->ai_family == AF_INET ? "%s%s" : "%s[%s]";
        int count = snprintf(resolve + used, sizeof(resolve) - used, format, a == t.peers ? "" : ",", ip);
        if (count < 0 || (size_t)count >= sizeof(resolve) - used) goto cleanup;
        used += count;
    }
    if (stopped(context)) { result = WEB_STOPPED; goto cleanup; }
    easy = curl_easy_init();
    pinned = curl_slist_append(NULL, resolve);
    if (!easy || !pinned) goto cleanup;
#define ADD(value) do { struct curl_slist *next = curl_slist_append(headers, (value)); if (!next) goto cleanup; headers = next; } while (0)
    ADD(accept);
    if (json) {
        ADD("Content-Type: application/json");
        ADD("MCP-Protocol-Version: 2025-11-25");
        if (session) ADD(session);
    }
#undef ADD
#define SET(option, value) do { if (curl_easy_setopt(easy, CURLOPT_##option, (value)) != CURLE_OK) goto cleanup; } while (0)
    SET(URL, url);
    SET(PROTOCOLS_STR, "https");
    SET(PROXY, "");
    SET(FOLLOWLOCATION, 0L);
    SET(FRESH_CONNECT, 1L);
    SET(FORBID_REUSE, 1L);
    SET(RESOLVE, pinned);
    SET(OPENSOCKETFUNCTION, open_socket);
    SET(OPENSOCKETDATA, &t);
    SET(SSL_VERIFYPEER, 1L);
    SET(SSL_VERIFYHOST, 2L);
    SET(NOSIGNAL, 1L);
    SET(TIMEOUT_MS, milliseconds);
    SET(HTTPHEADER, headers);
    SET(USERAGENT, "LocalCodingAgent/1.0");
    SET(ACCEPT_ENCODING, "");
    SET(WRITEFUNCTION, write_body);
    SET(WRITEDATA, &t);
    SET(HEADERFUNCTION, write_header);
    SET(HEADERDATA, &t);
    SET(NOPROGRESS, 0L);
    SET(XFERINFOFUNCTION, progress);
    SET(XFERINFODATA, &t);
    if (json) SET(POSTFIELDS, json);
#undef SET
    switch (curl_easy_perform(easy)) {
        case CURLE_OK: if (curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &result)) result = WEB_FAILED; break;
        case CURLE_OPERATION_TIMEDOUT: result = WEB_TIMEOUT; break;
        case CURLE_PEER_FAILED_VERIFICATION:
        case CURLE_SSL_CACERT_BADFILE:
        case CURLE_SSL_CONNECT_ERROR:
        case CURLE_SSL_CERTPROBLEM: result = WEB_TLS; break;
        case CURLE_ABORTED_BY_CALLBACK: result = WEB_STOPPED; break;
        case CURLE_WRITE_ERROR: result = WEB_FULL; break;
        default: break;
    }
cleanup:
    if (easy) curl_easy_cleanup(easy);
    curl_slist_free_all(headers);
    curl_slist_free_all(pinned);
    if (t.peers) freeaddrinfo(t.peers);
    if (local) freeifaddrs(local);
    return result;
}
