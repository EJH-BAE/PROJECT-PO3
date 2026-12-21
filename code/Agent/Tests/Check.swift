import Foundation

func rejects(_ block: () throws -> Void) {
  do {
    try block()
    fatalError("Expected rejection")
  } catch { return }
}
@main struct Check {
  @MainActor static func main() async throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: root, withIntermediateDirectories: false)
    defer { do { try fm.removeItem(at: root) } catch { print(error) } }
    let ws = Workspace(root)
    let file = "po3-test-" + UUID().uuidString
    try ws.change(file, from: nil, to: "a")
    let names = try ws.list("")
    precondition(names == [file])
    rejects { try ws.change(file, from: nil, to: "replace") }
    try ws.change(file, from: "a", to: "b")
    rejects { try ws.change(file, from: "a", to: "c") }
    try fm.createSymbolicLink(at: root.appendingPathComponent("link"), withDestinationURL: root)
    for bad in ["", "../file", "/tmp/a", ".env", "link/" + file] { rejects { _ = try ws.url(bad) } }
    let read = try ws.read(file)
    precondition(read == "b")
    try ws.change(file, from: "b", to: nil)
    precondition(!fm.fileExists(atPath: root.appendingPathComponent(file).path))
    rejects { _ = try Command.resolve(Action("github", "--help"), plugins: [:]) }
    let cat = try Command.resolve(
      Action("local.cat", "", "hello"), plugins: ["local.cat": URL(fileURLWithPath: "/bin/cat")])
    let output = try cat.run(in: root)
    precondition(output == "hello")
    let session = Session()
    session.folder = ws
    func waitForRequest() async throws {
      for _ in 0..<500 {
        if session.pending != nil { return }
        try await Task.sleep(for: .milliseconds(10))
      }
      throw Failure("Missing request: " + (session.entries.last?.body ?? session.status))
    }
    session.start(Action("create", "denied", "test"))
    try await waitForRequest()
    session.finish(false)
    await session.job?.value
    precondition(
      session.status == "취소됨" && !fm.fileExists(atPath: root.appendingPathComponent("denied").path))
    session.start(Action("ask", "", "question"))
    try await waitForRequest()
    session.answer = "답변"
    session.finish(true)
    await session.job?.value
    precondition(session.entries.last?.body == "답변")
    session.port = CommandLine.arguments[1]
    session.draft = "test"
    session.start()
    try await waitForRequest()
    precondition(session.pending?.title == "파일 추가")
    session.finish(true)
    try await waitForRequest()
    precondition(session.pending?.title == "답변 요청")
    session.answer = "OK"
    session.finish(true)
    await session.job?.value
    let actual = try ws.read("sample.txt")
    precondition(actual == "hello" && session.entries.last?.body == "done")
    print("PASS workspace, trash, conflict, paths, plugins, denial, answer, model loop")
  }
}
