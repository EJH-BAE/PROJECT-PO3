import SwiftUI

final class NotchPanel: NSPanel {
  override var canBecomeKey: Bool { true }
  func position(_ expanded: Bool) {
    guard let screen = NSScreen.screens.first(where: { $0.safeAreaInsets.top > 0 }) ?? NSScreen.main
    else { return }
    let size = expanded ? NSSize(width: 410, height: 276) : NSSize(width: 166, height: 26)
    let top = screen.frame.maxY - screen.safeAreaInsets.top
    setFrame(
      NSRect(
        x: screen.frame.midX - size.width / 2, y: top - size.height, width: size.width,
        height: size.height), display: true)
  }
}

struct Notch: View {
  @Bindable var session: Session
  weak var panel: NotchPanel?
  @Environment(\.openWindow) private var openWindow
  var body: some View {
    VStack(spacing: 0) {
      Button {
        session.expanded.toggle()
      } label: {
        HStack(spacing: 8) {
          Mark(width: 15)
          Text(session.status).font(.caption.bold()).lineLimit(1)
          Image(systemName: session.expanded ? "chevron.up" : "chevron.down").font(.caption2)
        }.frame(maxWidth: .infinity).frame(height: 26).contentShape(Rectangle())
      }.buttonStyle(.plain)
      if session.expanded {
        if let request = session.pending {
          Review(session: session, request: request)
        } else {
          VStack(alignment: .leading, spacing: 12) {
            Text(Model.name).foregroundStyle(lime).bold()
            Text(session.folder?.root.path ?? "폴더 미선택").lineLimit(1).truncationMode(.middle)
            Text(verbatim: session.entries.last?.body ?? "로컬 도구 사용 가능").lineLimit(4)
              .foregroundStyle(.secondary)
            Spacer()
            HStack {
              if session.busy { Button("중지") { session.stop() } }
              Spacer()
              Button("본창 열기") {
                session.expanded = false
                NSApp.activate()
                openWindow(id: "home")
                NSApp.windows.first(where: { $0.title == "PO3 Agent" })?.makeKeyAndOrderFront(nil)
              }.buttonStyle(Primary())
            }
          }.padding(18)
        }
      }
    }.frame(maxWidth: .infinity, maxHeight: .infinity).background(
      .black, in: UnevenRoundedRectangle(bottomLeadingRadius: 16, bottomTrailingRadius: 16)
    ).preferredColorScheme(.dark)
      .onChange(of: session.expanded) { _, value in panel?.position(value) }
      .onReceive(
        NotificationCenter.default.publisher(
          for: NSApplication.didChangeScreenParametersNotification)
      ) { _ in panel?.position(session.expanded) }
  }
}

@main struct AgentApp: App {
  let session = Session()
  let panel = NotchPanel(
    contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered,
    defer: false)
  var body: some Scene {
    Window("PO3 Agent", id: "home") {
      Home(session: session).onAppear {
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hidesOnDeactivate = false
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = NSHostingView(rootView: Notch(session: session, panel: panel))
        panel.position(session.expanded)
        panel.orderFrontRegardless()
      }
    }.defaultSize(width: 1040, height: 700).windowStyle(.hiddenTitleBar)
  }
}
