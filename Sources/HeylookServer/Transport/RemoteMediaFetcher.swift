import Darwin
import Foundation
import os

/// SSRF-hardened, streaming-capped remote media fetcher for `/v1/embeddings` URL inputs.
///
/// Validates every resolved DNS address against public-IP rules (both IPv4 and IPv6),
/// disables system proxies/cookies/caches, re-validates every redirect hop (up to 3),
/// and enforces `maxBytes` incrementally while streaming so unbounded or malicious
/// responses cannot OOM the server or reach loopback/LAN/tailnet/metadata endpoints.
public enum RemoteMediaFetcher: Sendable {
    public static let maxRedirects = 3
    public static let requestTimeoutSeconds: TimeInterval = 30
    public static let resourceTimeoutSeconds: TimeInterval = 120

    /// Returns `true` iff `addr` is a globally routable public IPv4 address.
    public static func isPublicIPv4(_ addr: in_addr) -> Bool {
        let ip = UInt32(bigEndian: addr.s_addr)
        // 0.0.0.0/8 (this network / unspecified)
        if (ip & 0xFF00_0000) == 0x0000_0000 { return false }
        // 10.0.0.0/8 (RFC 1918 private)
        if (ip & 0xFF00_0000) == 0x0A00_0000 { return false }
        // 100.64.0.0/10 (RFC 6598 CGNAT / Tailscale)
        if (ip & 0xFFC0_0000) == 0x6440_0000 { return false }
        // 127.0.0.0/8 (loopback)
        if (ip & 0xFF00_0000) == 0x7F00_0000 { return false }
        // 169.254.0.0/16 (link-local / cloud metadata)
        if (ip & 0xFFFF_0000) == 0xA9FE_0000 { return false }
        // 172.16.0.0/12 (RFC 1918 private)
        if (ip & 0xFFF0_0000) == 0xAC10_0000 { return false }
        // 192.0.0.0/24 (IETF protocol assignments)
        if (ip & 0xFFFF_FF00) == 0xC000_0000 { return false }
        // 192.0.2.0/24 (TEST-NET-1)
        if (ip & 0xFFFF_FF00) == 0xC000_0200 { return false }
        // 192.88.99.0/24 (6to4 relay anycast)
        if (ip & 0xFFFF_FF00) == 0xC058_6300 { return false }
        // 192.168.0.0/16 (RFC 1918 private)
        if (ip & 0xFFFF_0000) == 0xC0A8_0000 { return false }
        // 198.18.0.0/15 (benchmarking)
        if (ip & 0xFFFE_0000) == 0xC612_0000 { return false }
        // 198.51.100.0/24 (TEST-NET-2)
        if (ip & 0xFFFF_FF00) == 0xC633_6400 { return false }
        // 203.0.113.0/24 (TEST-NET-3)
        if (ip & 0xFFFF_FF00) == 0xCB00_7100 { return false }
        // 224.0.0.0/4 (multicast) and 240.0.0.0/4 (reserved / broadcast)
        if (ip & 0xE000_0000) == 0xE000_0000 { return false }
        return true
    }

    /// Returns `true` iff `addr` is a globally routable public IPv6 address.
    public static func isPublicIPv6(_ addr: in6_addr) -> Bool {
        var copy = addr
        let bytes: [UInt8] = withUnsafeBytes(of: &copy) { Array($0) }
        guard bytes.count == 16 else { return false }

        // IPv4-mapped IPv6 (::ffff:0:0/96): validate embedded IPv4 address.
        if bytes[0..<10].allSatisfy({ $0 == 0 }) && bytes[10] == 0xFF && bytes[11] == 0xFF {
            let v4BigEndian = (UInt32(bytes[12]) << 24)
                | (UInt32(bytes[13]) << 16)
                | (UInt32(bytes[14]) << 8)
                | UInt32(bytes[15])
            return isPublicIPv4(in_addr(s_addr: v4BigEndian.bigEndian))
        }

        // Unspecified (::), loopback (::1), IPv4-compatible (::/96)
        if bytes[0..<12].allSatisfy({ $0 == 0 }) { return false }
        // NAT64 well-known (64:ff9b::/96) & local-use (64:ff9b:1::/48)
        if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B {
            if bytes[4..<12].allSatisfy({ $0 == 0 }) { return false }
            if bytes[4] == 0x00 && bytes[5] == 0x01 { return false }
        }
        // Discard-only (100::/64)
        if bytes[0] == 0x01 && bytes[1] == 0x00 && bytes[2..<8].allSatisfy({ $0 == 0 }) { return false }
        // Unique Local Addresses (fc00::/7)
        if (bytes[0] & 0xFE) == 0xFC { return false }
        // Link-local unicast (fe80::/10)
        if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80 { return false }
        // Multicast (ff00::/8)
        if bytes[0] == 0xFF { return false }
        // 6to4 (2002::/16)
        if bytes[0] == 0x20 && bytes[1] == 0x02 { return false }
        // Special 2001::/16 sub-ranges: Teredo (2001:0000::/32), benchmarking (2001:0002::/48),
        // ORCHID (2001:0020::/28), documentation (2001:0db8::/32)
        if bytes[0] == 0x20 && bytes[1] == 0x01 {
            if bytes[2] == 0x00 && bytes[3] == 0x00 { return false }
            if bytes[2] == 0x00 && bytes[3] == 0x02 && bytes[4] == 0x00 && bytes[5] == 0x00 { return false }
            if bytes[2] == 0x00 && (bytes[3] & 0xF0) == 0x20 { return false }
            if bytes[2] == 0x0D && bytes[3] == 0xB8 { return false }
        }
        // Must be inside global unicast (2000::/3)
        return (bytes[0] & 0xE0) == 0x20
    }

    /// Validates that `url` uses `http(s)`, has no embedded credentials, and resolves
    /// exclusively to globally routable public IP addresses.
    public static func validatePublicURL(_ url: URL) throws {
        _ = try resolvePublicAddresses(for: url)
    }

    /// Resolves `url`'s host to validated globally routable numeric IP literal strings.
    public static func resolvePublicAddresses(for url: URL) throws -> [String] {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
            throw WorkbenchError.badRequest("Media URL must use http or https scheme")
        }
        if url.user != nil || url.password != nil {
            throw WorkbenchError.badRequest("Media URL must not contain embedded credentials")
        }
        guard let host = url.host?.trimmingCharacters(in: .whitespacesAndNewlines), !host.isEmpty else {
            throw WorkbenchError.badRequest("Media URL is missing a valid host")
        }
        if host.unicodeScalars.contains(where: { CharacterSet.whitespacesAndNewlines.contains($0) || CharacterSet.controlCharacters.contains($0) }) {
            throw WorkbenchError.badRequest("Media URL host contains invalid characters")
        }

        // Fast-path IP literals without DNS lookup (avoids network dependency in offline tests).
        var literal4 = in_addr()
        if host.withCString({ inet_pton(AF_INET, $0, &literal4) }) == 1 {
            guard isPublicIPv4(literal4) else {
                throw WorkbenchError.badRequest("Media URL host '\(host)' is not a public IP address")
            }
            return [host]
        }
        var literal6 = in6_addr()
        if host.withCString({ inet_pton(AF_INET6, $0, &literal6) }) == 1 {
            guard isPublicIPv6(literal6) else {
                throw WorkbenchError.badRequest("Media URL host '\(host)' is not a public IP address")
            }
            return [host]
        }

        if host.lowercased() == "localhost" || host.lowercased().hasSuffix(".localhost") || host.lowercased().hasSuffix(".local") {
            throw WorkbenchError.badRequest("Media URL host '\(host)' is not allowed")
        }

        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        let rc = host.withCString { cHost in
            getaddrinfo(cHost, nil, &hints, &result)
        }
        guard rc == 0, let first = result else {
            throw WorkbenchError.badRequest("Failed to resolve media URL host '\(host)'")
        }
        defer { freeaddrinfo(first) }

        var resolvedIPs: [String] = []
        var cursor: UnsafeMutablePointer<addrinfo>? = first
        while let current = cursor {
            if let sa = current.pointee.ai_addr {
                switch Int32(sa.pointee.sa_family) {
                case AF_INET:
                    var sin = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                    guard isPublicIPv4(sin.sin_addr) else {
                        throw WorkbenchError.badRequest("Media URL host '\(host)' resolves to a non-public IP address")
                    }
                    var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                    if inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
                        resolvedIPs.append(String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self))
                    }
                case AF_INET6:
                    var sin6 = sa.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee }
                    guard isPublicIPv6(sin6.sin6_addr) else {
                        throw WorkbenchError.badRequest("Media URL host '\(host)' resolves to a non-public IP address")
                    }
                    var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
                    if inet_ntop(AF_INET6, &sin6.sin6_addr, &buf, socklen_t(INET6_ADDRSTRLEN)) != nil {
                        resolvedIPs.append(String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self))
                    }
                default:
                    throw WorkbenchError.badRequest("Media URL host '\(host)' resolved to an unsupported address family")
                }
            }
            cursor = current.pointee.ai_next
        }

        guard !resolvedIPs.isEmpty else {
            throw WorkbenchError.badRequest("Media URL host '\(host)' resolved to no addresses")
        }
        return resolvedIPs
    }

    private static func isPublicIPLiteral(_ rawAddress: String) -> Bool {
        let trimmed = rawAddress.trimmingCharacters(in: .whitespacesAndNewlines)
        var addr4 = in_addr()
        if trimmed.withCString({ inet_pton(AF_INET, $0, &addr4) }) == 1 {
            return isPublicIPv4(addr4)
        }
        var addr6 = in6_addr()
        if trimmed.withCString({ inet_pton(AF_INET6, $0, &addr6) }) == 1 {
            return isPublicIPv6(addr6)
        }
        return false
    }

    internal static func pinHTTPRequestIfPlaintext(
        _ request: URLRequest,
        resolvedIPs: [String]
    ) throws -> (request: URLRequest, pinnedIP: String?) {
        guard let url = request.url,
              url.scheme?.lowercased() == "http",
              let originalHost = url.host,
              let pinnedIP = resolvedIPs.first,
              pinnedIP != originalHost else {
            return (request, nil)
        }
        guard var comps = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            throw WorkbenchError.badRequest("Failed to construct pinned media URL")
        }
        comps.host = pinnedIP.contains(":") ? "[\(pinnedIP)]" : pinnedIP
        guard let pinnedURL = comps.url else {
            throw WorkbenchError.badRequest("Failed to construct pinned media URL")
        }
        var pinned = request
        pinned.url = pinnedURL
        let hostHeader = url.port.map { "\(originalHost):\($0)" } ?? originalHost
        pinned.setValue(hostHeader, forHTTPHeaderField: "Host")
        return (pinned, pinnedIP)
    }

    private final class RedirectGuardDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        private struct State {
            var hops: Int = 0
            var blockedError: Error? = nil
            var lastPinnedIP: String? = nil
            var metricsFinished: Bool = false
            var metricsWaiters: [CheckedContinuation<Void, Never>] = []
        }

        private let state = OSAllocatedUnfairLock(initialState: State())

        var recordedError: Error? {
            state.withLock { $0.blockedError }
        }

        func setInitialPinnedIP(_ ip: String?) {
            state.withLock { $0.lastPinnedIP = ip }
        }

        private func finishMetrics() {
            let waiters: [CheckedContinuation<Void, Never>] = state.withLock { st in
                st.metricsFinished = true
                let w = st.metricsWaiters
                st.metricsWaiters.removeAll()
                return w
            }
            for w in waiters {
                w.resume()
            }
        }

        func waitForMetrics(timeoutNanoseconds: UInt64 = 2_000_000_000) async {
            let alreadyDone = state.withLock { $0.metricsFinished }
            if alreadyDone { return }
            let timerTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: timeoutNanoseconds)
                self?.finishMetrics()
            }
            defer { timerTask.cancel() }
            await withTaskCancellationHandler {
                await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                    let shouldResumeNow: Bool = state.withLock { st in
                        if st.metricsFinished {
                            return true
                        }
                        st.metricsWaiters.append(cont)
                        return false
                    }
                    if shouldResumeNow {
                        cont.resume()
                    }
                }
            } onCancel: {
                self.finishMetrics()
            }
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping @Sendable (URLRequest?) -> Void
        ) {
            let (canFollow, prevPinnedIP): (Bool, String?) = state.withLock { st in
                if st.hops >= RemoteMediaFetcher.maxRedirects {
                    st.blockedError = WorkbenchError.badRequest("Media URL exceeded maximum redirect count (\(RemoteMediaFetcher.maxRedirects))")
                    return (false, st.lastPinnedIP)
                }
                st.hops += 1
                return (true, st.lastPinnedIP)
            }
            guard canFollow else {
                completionHandler(nil)
                return
            }
            guard let nextURL = request.url else {
                state.withLock { st in
                    st.blockedError = WorkbenchError.badRequest("Media URL redirect missing target URL")
                }
                completionHandler(nil)
                return
            }
            do {
                let resolvedIPs = try RemoteMediaFetcher.resolvePublicAddresses(for: nextURL)
                var nextReq = request
                // Clear any stale pinned Host header on cross-host redirects so virtual-hosted
                // HTTPS or IP-literal targets don't receive the previous hop's Host.
                let nextHostNormalized = nextURL.host?.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
                if prevPinnedIP == nil || nextHostNormalized != prevPinnedIP {
                    nextReq.setValue(nil, forHTTPHeaderField: "Host")
                }
                let (pinned, newPinnedIP) = try RemoteMediaFetcher.pinHTTPRequestIfPlaintext(nextReq, resolvedIPs: resolvedIPs)
                state.withLock { st in
                    if let newPinnedIP {
                        st.lastPinnedIP = newPinnedIP
                    } else if nextHostNormalized != prevPinnedIP {
                        st.lastPinnedIP = nil
                    }
                }
                completionHandler(pinned)
            } catch {
                state.withLock { st in
                    st.blockedError = error
                }
                completionHandler(nil)
            }
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            didFinishCollecting metrics: URLSessionTaskMetrics
        ) {
            for tx in metrics.transactionMetrics {
                if let remote = tx.remoteAddress, !remote.isEmpty, !RemoteMediaFetcher.isPublicIPLiteral(remote) {
                    state.withLock { st in
                        if st.blockedError == nil {
                            st.blockedError = WorkbenchError.badRequest("Media URL connected to a non-public IP address")
                        }
                    }
                    break
                }
            }
            finishMetrics()
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            didCompleteWithError error: Error?
        ) {
            finishMetrics()
        }
    }

    /// Fetches a remote `http(s)` media resource with SSRF validation, proxy disabled,
    /// redirect re-validation, and incremental streaming byte enforcement (`maxBytes`).
    public static func fetch(
        url: URL,
        maxBytes: Int,
        itemIndex: Int,
        kind: String
    ) async throws -> Data {
        let resolvedIPs = try resolvePublicAddresses(for: url)
        guard maxBytes > 0 else {
            throw WorkbenchError.unprocessable(
                message: "input[\(itemIndex)]: \(kind) payload exceeds media size limit"
            )
        }

        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpCookieStorage = nil
        cfg.urlCache = nil
        cfg.httpShouldSetCookies = false
        cfg.timeoutIntervalForRequest = requestTimeoutSeconds
        cfg.timeoutIntervalForResource = resourceTimeoutSeconds
        cfg.connectionProxyDictionary = [:]

        let delegate = RedirectGuardDelegate()
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }

        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        let (pinnedReq, initialPinnedIP) = try pinHTTPRequestIfPlaintext(req, resolvedIPs: resolvedIPs)
        req = pinnedReq
        delegate.setInitialPinnedIP(initialPinnedIP)

        let (asyncBytes, resp): (URLSession.AsyncBytes, URLResponse)
        do {
            (asyncBytes, resp) = try await session.bytes(for: req)
        } catch is CancellationError {
            throw CancellationError()
        } catch let urlErr as URLError where urlErr.code == .cancelled || Task.isCancelled {
            throw CancellationError()
        } catch {
            if Task.isCancelled {
                throw CancellationError()
            }
            if let blocked = delegate.recordedError {
                throw blocked
            }
            throw WorkbenchError.badRequest("input[\(itemIndex)]: failed to fetch media URL (\(error.localizedDescription))")
        }

        if let blocked = delegate.recordedError {
            throw blocked
        }
        if let httpResp = resp as? HTTPURLResponse, !(200...299).contains(httpResp.statusCode) {
            throw WorkbenchError.badRequest("input[\(itemIndex)]: failed to fetch media URL (HTTP \(httpResp.statusCode))")
        }
        if resp.expectedContentLength > Int64(maxBytes) {
            throw WorkbenchError.unprocessable(
                message: "input[\(itemIndex)]: \(kind) payload exceeds \(max(1, maxBytes / (1024 * 1024))) MiB limit"
            )
        }

        var out = Data()
        let initialCap = resp.expectedContentLength > 0
            ? min(Int(resp.expectedContentLength), min(maxBytes, 256 * 1024))
            : min(maxBytes, 64 * 1024)
        if initialCap > 0 {
            out.reserveCapacity(initialCap)
        }

        do {
            for try await byte in asyncBytes {
                if (out.count & 0xFFF) == 0 {
                    try Task.checkCancellation()
                }
                if out.count >= maxBytes {
                    throw WorkbenchError.unprocessable(
                        message: "input[\(itemIndex)]: \(kind) payload exceeds \(max(1, maxBytes / (1024 * 1024))) MiB limit"
                    )
                }
                out.append(byte)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch let urlErr as URLError where urlErr.code == .cancelled || Task.isCancelled {
            throw CancellationError()
        } catch let wbErr as WorkbenchError {
            throw wbErr
        } catch {
            if Task.isCancelled {
                throw CancellationError()
            }
            if let blocked = delegate.recordedError {
                throw blocked
            }
            throw WorkbenchError.badRequest("input[\(itemIndex)]: failed while reading media URL (\(error.localizedDescription))")
        }
        await delegate.waitForMetrics()
        if let blocked = delegate.recordedError {
            throw blocked
        }
        return out
    }
}
