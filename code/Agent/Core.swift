import Foundation

struct Failure: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}

struct Workspace {
  let root: URL
  private let fm = FileManager.default

  init(_ folder: URL) { root = folder.standardizedFileURL.resolvingSymlinksInPath() }

  func url(_ path: String) throws -> URL {
    var item = root
    for part in path.components(separatedBy: "/") {
      guard !part.isEmpty, !part.hasPrefix("."), !part.contains("\0"),
        !part.contains(where: { $0.isNewline })
      else { throw Failure("작업 폴더 안의 일반 경로를 입력하세요.") }
      item.appendPathComponent(part)
      if fm.fileExists(atPath: item.path) {
        let attrs = try fm.attributesOfItem(atPath: item.path)
        guard let type = attrs[.type] as? FileAttributeType,
          type == .typeDirectory || type == .typeRegular
        else { throw Failure("링크와 특수 파일은 지원하지 않습니다.") }
      } else if (try? fm.destinationOfSymbolicLink(atPath: item.path)) != nil {
        throw Failure("심볼릭 링크는 지원하지 않습니다.")
      }
    }
    return item
  }

  func list(_ path: String) throws -> [String] {
    let folder = path.isEmpty ? root : try url(path)
    let items = try fm.contentsOfDirectory(
      at: folder, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
      options: .skipsHiddenFiles)
    return try items.compactMap { item in
      let values = try item.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
      guard values.isSymbolicLink != true else { return nil }
      return item.lastPathComponent + (values.isDirectory == true ? "/" : "")
    }.sorted()
  }

  func read(_ path: String) throws -> String {
    let file = try url(path)
    let data = try Data(contentsOf: file, options: .mappedIfSafe)
    guard data.count <= 512 * 1024, !data.contains(0),
      let value = String(data: data, encoding: .utf8)
    else { throw Failure("512 KB 이하 UTF-8 텍스트만 지원합니다.") }
    return value
  }

  func change(_ path: String, from original: String?, to updated: String?) throws {
    let file = try url(path)
    if let original {
      guard try read(path).utf8.elementsEqual(original.utf8) else {
        throw Failure("파일이 변경됐습니다. 다시 열어 주세요.")
      }
    }
    if let updated {
      guard updated.utf8.count <= 512 * 1024, !updated.contains("\0") else {
        throw Failure("텍스트 크기나 형식을 확인하세요.")
      }
      try Data(updated.utf8).write(
        to: file, options: original == nil ? .withoutOverwriting : .atomic)
    } else if original != nil {
      try fm.trashItem(at: file, resultingItemURL: nil)
    } else {
      throw Failure("삭제할 파일이 없습니다.")
    }
  }
}

struct Action: Codable {
  let tool: String
  var path: String = ""
  var text: String = ""
  init(_ tool: String, _ path: String = "", _ text: String = "") {
    self.tool = tool
    self.path = path
    self.text = text
  }
  static func parse(_ content: String) throws -> Action? {
    guard content.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("{") else { return nil }
    let fields = try JSONDecoder().decode([String: String].self, from: Data(content.utf8))
    guard let name = fields["tool"] else { return nil }
    if ["create", "edit", "ask"].contains(name), fields["text"] == nil {
      throw Failure("text 필드가 없습니다.")
    }
    return Action(name, fields["path"] ?? "", fields["text"] ?? "")
  }
}

struct Command {
  let executable: URL
  let arguments: [String]
  let input: String
  static func resolve(_ action: Action, plugins: [String: URL]) throws -> Command {
    if action.tool == "github" {
      let repo = action.path
      guard
        repo.isEmpty || repo.wholeMatch(of: /[A-Za-z0-9_-]+\/[A-Za-z0-9_][A-Za-z0-9_.-]*/) != nil
      else { throw Failure("owner/repo 형식으로 입력하세요.") }
      guard
        let path = ["/opt/homebrew/bin/gh", "/usr/local/bin/gh"].first(
          where: FileManager.default.isExecutableFile)
      else { throw Failure("GitHub CLI가 필요합니다.") }
      return Command(
        executable: URL(fileURLWithPath: path),
        arguments: repo.isEmpty
          ? ["repo", "list", "--limit", "20"] : ["issue", "list", "--repo", repo, "--limit", "20"],
        input: "")
    }
    guard let url = plugins[action.tool] else { throw Failure("등록되지 않은 도구입니다.") }
    return Command(executable: url, arguments: [], input: action.text)
  }

  func run(in directory: URL) throws -> String {
    let fm = FileManager.default
    let scratch = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(
      at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer {
      do { try fm.removeItem(at: scratch) } catch { NSLog("%@", error.localizedDescription) }
    }
    let source = scratch.appendingPathComponent("input")
    let result = scratch.appendingPathComponent("result")
    try Data(input.utf8).write(to: source)
    try Data().write(to: result)
    let process = Process()
    process.executableURL = executable
    process.arguments = arguments
    process.currentDirectoryURL = directory
    process.standardInput = try FileHandle(forReadingFrom: source)
    let output = try FileHandle(forWritingTo: result)
    process.standardOutput = output
    process.standardError = output
    var env = [
      "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
      "HOME": fm.homeDirectoryForCurrentUser.path, "GH_PROMPT_DISABLED": "1",
    ]
    if let lang = ProcessInfo.processInfo.environment["LANG"] { env["LANG"] = lang }
    process.environment = env
    try process.run()
    let end = Date().addingTimeInterval(30)
    while process.isRunning {
      if try Date() > end || Task.isCancelled || output.offset() > 1_048_576 {
        process.terminate()
        throw Failure("도구 중단 · 취소 또는 시간/출력 한도 초과")
      }
      Thread.sleep(forTimeInterval: 0.05)
    }
    let data = try FileHandle(forReadingFrom: result).read(upToCount: 65536) ?? Data()
    let string = String(decoding: data, as: UTF8.self)
    guard process.terminationStatus == 0 else {
      throw Failure("종료 코드 \(process.terminationStatus)\n\(string)")
    }
    return string.isEmpty ? "완료" : string
  }
}

final class Model: NSObject, URLSessionTaskDelegate {
  static let name = "po3-1.0a"
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    completionHandler(nil)
  }
  func reply(port: String, messages: [[String: String]]) async throws -> String {
    guard let number = UInt16(port), number > 0,
      let url = URL(string: "http://127.0.0.1:\(number)/v1/chat/completions")
    else { throw Failure("포트 번호를 확인하세요.") }
    var request = URLRequest(url: url, timeoutInterval: 120)
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    request.httpBody = try JSONSerialization.data(withJSONObject: [
      "model": Self.name, "messages": messages, "stream": false,
    ])
    let session = URLSession(configuration: .ephemeral, delegate: self, delegateQueue: nil)
    defer { session.invalidateAndCancel() }
    let (data, response) = try await session.data(for: request)
    guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
      throw Failure("모델 응답 오류 · HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0)")
    }
    struct Response: Decodable {
      struct Choice: Decodable {
        struct Message: Decodable { let content: String }
        let message: Message
      }
      let choices: [Choice]
    }
    guard
      let value = try JSONDecoder().decode(Response.self, from: data).choices.first?.message
        .content,
      !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    else { throw Failure("모델의 응답이 비어 있습니다.") }
    return value
  }
}
