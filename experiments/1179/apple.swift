import Foundation
import Network
import Security

func certificate(_ name: String) throws -> SecCertificate {
    let data = try Data(contentsOf: URL(fileURLWithPath: name + ".der"))
    return SecCertificateCreateWithData(nil, data as CFData)!
}

let root = try certificate("root")
let leaf = try certificate("leaf")
for custom in [false, true] {
    var trust: SecTrust?
    let policy = SecPolicyCreateSSL(true, "localhost" as CFString)
    precondition(SecTrustCreateWithCertificates([leaf, root] as CFArray, policy, &trust) == 0)
    if custom {
        precondition(SecTrustSetAnchorCertificates(trust!, [root] as CFArray) == 0)
    }
    var allowed: DarwinBoolean = false
    precondition(SecTrustGetNetworkFetchAllowed(trust!, &allowed) == 0)
    var error: CFError?
    let accepted = SecTrustEvaluateWithError(trust!, &error)
    print("SecTrust custom anchor:", custom, "network allowed:", allowed.boolValue, "accepted:", accepted)
    if let error = error { print(error) }
}

let tls = NWProtocolTLS.Options()
sec_protocol_options_set_min_tls_protocol_version(tls.securityProtocolOptions, .TLSv13)
let queue = DispatchQueue(label: "probe")
sec_protocol_options_set_verify_block(tls.securityProtocolOptions, { _, candidate, complete in
    let trust = sec_trust_copy_ref(candidate).takeRetainedValue()
    guard SecTrustSetAnchorCertificates(trust, [root] as CFArray) == 0,
          SecTrustSetPolicies(trust, SecPolicyCreateSSL(true, "localhost" as CFString)) == 0
    else { complete(false); return }
    complete(SecTrustEvaluateWithError(trust, nil))
}, queue)
let conn = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(CommandLine.arguments[1])!,
                        using: NWParameters(tls: tls))
conn.stateUpdateHandler = { state in
    switch state {
    case .ready:
        let meta = conn.metadata(definition: NWProtocolTLS.definition) as! NWProtocolTLS.Metadata
        print("NWConnection TLS 1.3:", sec_protocol_metadata_get_negotiated_tls_protocol_version(meta.securityProtocolMetadata) == .TLSv13)
        conn.cancel()
        exit(0)
    case .failed(let error):
        print(error)
        exit(1)
    default: break
    }
}
conn.start(queue: queue)
dispatchMain()
