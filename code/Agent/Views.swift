import SwiftUI

let lime = Color(red: 0.85, green: 0.96, blue: 0.37)
let ink = Color(red: 0.058, green: 0.069, blue: 0.068)

struct Mark: View {
  let width: CGFloat
  var body: some View {
    Image("Logo").resizable().frame(width: width, height: width).clipShape(
      RoundedRectangle(cornerRadius: width * 0.24))
  }
}

struct Primary: ButtonStyle {
  func makeBody(configuration: Configuration) -> some View {
    configuration.label.font(.headline).padding(.horizontal, 15).frame(height: 34).background(
      lime.opacity(configuration.isPressed ? 0.6 : 1), in: Capsule()
    ).foregroundStyle(.black)
  }
}

struct Review: View {
  @Bindable var session: Session
  let request: Entry
  var body: some View {
    let asking = request.title == "답변 요청"
    VStack(alignment: .leading, spacing: 12) {
      Label(request.title, systemImage: asking ? "bubble.left" : "lock.shield").foregroundStyle(
        lime
      ).bold()
      ScrollView {
        Text(verbatim: request.body).font(.system(.body, design: .monospaced)).frame(
          maxWidth: .infinity, alignment: .leading
        ).textSelection(.enabled)
      }
      if asking {
        TextField("답변 입력", text: $session.answer).textFieldStyle(.roundedBorder).onSubmit {
          if !session.answer.isEmpty { session.finish(true) }
        }
      }
      HStack {
        Spacer()
        Button("거절") { session.finish(false) }
        Button(asking ? "답변 보내기" : "한 번 허용") { session.finish(true) }.buttonStyle(Primary())
          .disabled(asking && session.answer.isEmpty)
      }
    }.padding(18).background(.black, in: RoundedRectangle(cornerRadius: 20))
  }
}

typealias LocalState<Value> = SwiftUI.State<Value>
struct Home: View {
  @Bindable var session: Session
  @LocalState<Int> private var page = 0
  @LocalState<String> private var repo = ""
  @LocalState<String> private var input = ""
  @LocalState<String> private var path = ""
  @LocalState<String?> private var original: String?
  @LocalState<Bool> private var editing = false
  @LocalState<String> private var content = ""
  @LocalState<String> private var subdir = ""
  @LocalState<[String]> private var items: [String] = []
  @LocalState<String> private var errorText = ""
  let titles = ["대화", "파일", "도구", "모델 연결"]
  let icons = ["bubble.left.and.bubble.right", "folder", "square.grid.2x2", "slider.horizontal.3"]
  var dirty: Bool { editing && (original ?? "") != content }
  func refresh() {
    do { items = try session.folder?.list(subdir) ?? [] } catch {
      items = []
      errorText = error.localizedDescription
    }
  }
  func selectFolder() {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    guard panel.runModal() == .OK, let url = panel.url else { return }
    session.reset()
    session.folder = Workspace(url)
    subdir = ""
    editing = false
    refresh()
    page = 1
  }
  func register() {
    let panel = NSOpenPanel()
    guard panel.runModal() == .OK, let url = panel.url else { return }
    let name = "local." + url.lastPathComponent
    guard FileManager.default.isExecutableFile(atPath: url.path), session.plugins[name] == nil
    else {
      errorText = "실행 권한과 중복된 이름을 확인하세요."
      return
    }
    session.plugins[name] = url
  }
  var body: some View {
    HStack(spacing: 0) {
      VStack(alignment: .leading, spacing: 8) {
        HStack {
          Mark(width: 33)
          Text("PO3 Agent").font(.title3.bold())
        }.padding(.bottom, 24)
        Button {
          session.reset()
          page = 0
        } label: {
          Label("새 대화", systemImage: "plus").frame(maxWidth: .infinity)
        }.buttonStyle(Primary()).disabled(session.busy)
        ForEach(titles.indices, id: \.self) { i in
          Button {
            page = i
            if i == 1 { refresh() }
          } label: {
            Label(titles[i], systemImage: icons[i]).frame(maxWidth: .infinity, alignment: .leading)
              .padding(10).background(
                .white.opacity(page == i ? 0.09 : 0), in: RoundedRectangle(cornerRadius: 10)
              ).contentShape(Rectangle())
          }.buttonStyle(.plain).foregroundStyle(page == i ? lime : .secondaryColor)
        }
        Spacer()
        Text("WORKSPACE").tracking(2).font(.caption2).foregroundStyle(.secondary)
        Button {
          selectFolder()
        } label: {
          Label(session.folder?.root.lastPathComponent ?? "폴더 선택", systemImage: "folder.badge.plus")
            .lineLimit(1)
        }.disabled(session.busy || dirty).help(session.folder?.root.path ?? "폴더 선택")
        Divider().padding(.vertical, 8)
        Label(Model.name, systemImage: "cpu").font(.system(.body, design: .monospaced))
        Text("127.0.0.1 · " + session.port).foregroundStyle(.secondary).font(.caption)
      }.padding(20).frame(width: 200).background(.black.opacity(0.28))
      VStack(spacing: 18) {
        HStack {
          Text(titles[page]).font(.headline)
          Spacer()
          if session.busy {
            ProgressView().controlSize(.small)
            Button("중지") { session.stop() }
          }
          Text(session.status).foregroundStyle(lime).font(.caption.bold())
        }
        Divider()
        switch page {
        case 1: files
        case 2: tools
        case 3: settings
        default: chat
        }
      }.padding(24).frame(maxWidth: .infinity, maxHeight: .infinity)
    }.frame(minWidth: 860, minHeight: 580).background(ink)
      .overlay {
        if let request = session.pending {
          ZStack {
            Color.black.opacity(0.58)
            Review(session: session, request: request).frame(width: 540, height: 360)
          }
        }
      }
      .alert(
        "PO3 Agent",
        isPresented: Binding(get: { !errorText.isEmpty }, set: { if !$0 { errorText = "" } })
      ) {
        Button("확인") { errorText = "" }
      } message: {
        Text(errorText)
      }
      .onChange(of: session.busy) { _, busy in
        if !busy {
          if page == 1 { refresh() }
          if page != 0, session.status == "오류" { errorText = session.entries.last?.body ?? "오류" }
        }
      }
      .preferredColorScheme(.dark).tint(lime)
  }

  var chat: some View {
    VStack {
      if session.entries.isEmpty {
        Spacer()
        Mark(width: 62)
        Text("어디서 시작할까요?").font(.system(size: 28, weight: .semibold)).padding(.top, 10)
        Text("로컬 도구는 지금 사용할 수 있어요. 대화에는 모델 서버가 필요합니다.").foregroundStyle(.secondary)
        HStack(spacing: 12) {
          ForEach(1...3, id: \.self) { i in
            Button {
              page = i
              if i == 1 { refresh() }
            } label: {
              VStack(alignment: .leading, spacing: 18) {
                Image(systemName: icons[i]).font(.title2).foregroundStyle(lime)
                HStack {
                  Text(["", "파일 열기", "도구 관리", "모델 연결"][i])
                  Spacer()
                  Image(systemName: "arrow.up.right").foregroundStyle(.secondary)
                }
              }.padding(16).frame(width: 155).background(
                .white.opacity(0.055), in: RoundedRectangle(cornerRadius: 16))
            }.buttonStyle(.plain)
          }
        }.padding(.top, 24)
        Spacer()
      } else {
        ScrollViewReader { proxy in
          ScrollView {
            LazyVStack(alignment: .leading, spacing: 20) {
              ForEach(session.entries) { entry in
                VStack(alignment: .leading, spacing: 6) {
                  Text(entry.title).foregroundStyle(entry.title == "오류" ? .orange : lime).bold()
                  Text(verbatim: entry.body).textSelection(.enabled).lineSpacing(4)
                }.frame(maxWidth: .infinity, alignment: .leading).id(entry.id)
              }
            }
          }.onChange(of: session.entries.count) { _, _ in
            if let last = session.entries.last { proxy.scrollTo(last.id, anchor: .bottom) }
          }
        }
      }
      VStack(alignment: .leading, spacing: 16) {
        TextField("PO3에 작업 요청하기", text: $session.draft, axis: .vertical).textFieldStyle(.plain)
          .lineLimit(2...6).font(.title3)
        HStack {
          Label(session.folder?.root.lastPathComponent ?? "폴더 미선택", systemImage: "folder")
            .foregroundStyle(.secondary)
          Spacer()
          Button {
            session.start()
          } label: {
            Image(systemName: "arrow.up").bold()
          }.keyboardShortcut(.return, modifiers: .command).buttonStyle(Primary()).disabled(
            session.busy || session.draft.isEmpty
          ).help("보내기 ⌘↩")
        }
      }.padding(17).background(.white.opacity(0.065), in: RoundedRectangle(cornerRadius: 20))
    }.frame(maxWidth: 760)
  }

  @ViewBuilder var files: some View {
    if session.folder == nil {
      Spacer()
      Button("작업 폴더 선택") { selectFolder() }.buttonStyle(Primary()).disabled(session.busy)
      Spacer()
    } else {
      HStack {
        VStack(alignment: .leading) {
          HStack {
            Button("상위") {
              subdir = (subdir as NSString).deletingLastPathComponent
              refresh()
            }.disabled(subdir.isEmpty || dirty)
            Button("새 파일") {
              original = nil
              content = ""
              path = subdir.isEmpty ? "" : subdir + "/"
              editing = true
            }.disabled(dirty)
            Button {
              refresh()
            } label: {
              Image(systemName: "arrow.clockwise")
            }
          }
          Text("/" + subdir).lineLimit(1).foregroundStyle(.secondary)
          ScrollView {
            LazyVStack(alignment: .leading, spacing: 10) {
              ForEach(items, id: \.self) { item in
                Button {
                  let next = (subdir.isEmpty ? "" : subdir + "/") + item
                  if item.hasSuffix("/") {
                    subdir = String(next.dropLast())
                    refresh()
                    return
                  }
                  do {
                    content = try session.folder?.read(next) ?? ""
                    path = next
                    original = content
                    editing = true
                  } catch { errorText = error.localizedDescription }
                } label: {
                  Label(item, systemImage: item.hasSuffix("/") ? "folder" : "doc").lineLimit(1)
                }.buttonStyle(.plain).disabled(dirty)
              }
            }
          }
        }.frame(width: 185)
        Divider()
        if editing {
          VStack {
            TextField("파일 이름", text: $path).disabled(original != nil)
            TextEditor(text: $content).font(.system(.body, design: .monospaced))
              .scrollContentBackground(.hidden)
            HStack {
              if original != nil {
                Button("휴지통으로 이동", role: .destructive) {
                  session.start(Action("delete", path), original: original) {
                    editing = false
                    refresh()
                  }
                }
              }
              Spacer()
              Button(dirty ? "변경 취소" : "닫기") { editing = false }
              Button("저장") {
                session.start(
                  Action(original == nil ? "create" : "edit", path, content), original: original
                ) {
                  original = content
                  refresh()
                }
              }.buttonStyle(Primary()).disabled(path.isEmpty)
            }
          }
        } else {
          Text("UTF-8 텍스트 파일을 선택하세요.").foregroundStyle(.secondary).frame(maxWidth: .infinity)
        }
      }.disabled(session.busy)
    }
  }

  var tools: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 18) {
        Text("GitHub").font(.title2.bold())
        Text("이 Mac의 GitHub CLI 인증을 사용합니다.").foregroundStyle(.secondary)
        HStack {
          TextField("owner/repo · 비우면 내 저장소", text: $repo)
          Button(repo.isEmpty ? "저장소 조회" : "이슈 조회") {
            session.start(Action("github", repo))
            page = 0
          }
        }
        Divider()
        HStack {
          Text("로컬 도구").font(.title2.bold())
          Spacer()
          Button("실행 파일 연결") { register() }
        }
        Text("신뢰하는 프로그램만 등록하세요. 입력은 표준 입력으로 전달되며 연결은 앱 종료 시 해제됩니다.").foregroundStyle(.secondary)
        TextField("도구에 전달할 내용", text: $input, axis: .vertical)
        ForEach(session.plugins.keys.sorted(), id: \.self) { name in
          HStack {
            Text(name)
            Spacer()
            Button("실행") {
              session.start(Action(name, "", input))
              page = 0
            }
            Button("해제") { session.plugins[name] = nil }
          }
        }
        Divider()
        Button("노치 질문 테스트") {
          session.start(Action("ask", "", "어떤 작업부터 시작할까요?"))
          page = 0
        }
      }
    }.disabled(session.busy)
  }

  var settings: some View {
    VStack(alignment: .leading, spacing: 18) {
      Text(Model.name).font(.largeTitle.bold())
      Text("OpenAI 호환 로컬 서버의 포트를 입력하세요.").foregroundStyle(.secondary)
      HStack {
        Text("http://127.0.0.1:")
        TextField("8000", text: $session.port).frame(width: 70)
        Text("/v1/chat/completions")
      }.font(.system(.body, design: .monospaced))
      Button("테스트 메시지 보내기") {
        session.draft = "안녕, 모델 연결을 확인하고 있어. 짧게 답해 줘."
        session.start()
        page = 0
      }.buttonStyle(Primary())
      Text("대화와 승인한 도구 결과는 이 서버에 전달됩니다. 새 대화를 시작하면 앱의 대화 기록이 지워집니다.").foregroundStyle(.secondary)
      Spacer()
    }.frame(maxWidth: .infinity, alignment: .leading).disabled(session.busy).onChange(
      of: session.port
    ) { _, value in
      if let number = UInt16(value), number > 0 { UserDefaults.standard.set(value, forKey: "port") }
      session.history = []
    }
  }
}
extension Color { static let secondaryColor = Color.white.opacity(0.72) }
