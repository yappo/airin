#pragma once
#include <stddef.h>
#include <stdbool.h>

/// A single HTTPS request. No shared cookies, credentials, redirects or connection pool.
typedef bool (*WebReceive)(void *context, const unsigned char *bytes, size_t count, bool header);
typedef bool (*WebStopped)(void *context);
enum { WEB_FORBIDDEN = -1, WEB_FAILED = -2, WEB_TIMEOUT = -3, WEB_STOPPED = -4, WEB_FULL = -5, WEB_TLS = -6 };

bool web_public_address(const char *literal);
long web_request(const char *url, const char *hostname, const char *accept, const char *json,
                 const char *session, long milliseconds, void *context,
                 WebReceive receive, WebStopped stopped);
