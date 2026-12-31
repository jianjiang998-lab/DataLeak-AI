import SwiftUI
import AppKit

struct Summary: Decodable {
    let images, pairs, exact, pending, skipped: Int
    let report: String
    let version: String
}

struct ScanTask {
    static let files = FileManager.default
    static let reports = files.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("DataLeak AI/Reports", isDirectory: true)

    static func job(input: URL, output: URL, zh: Bool, exact: Bool) throws -> Process {
        guard let root = Bundle.main.resourceURL else { throw CocoaError(.fileNoSuchFile) }
        let child = Process()
        child.executableURL = root.appendingPathComponent("Engine/DataLeakEngine")
        child.arguments = [input.path, "--out", output.path, "--progress", "--json",
                           "--lang", zh ? "zh" : "en", "--encoder", exact ? "exact" : "classic"]
        child.currentDirectoryURL = output.deletingLastPathComponent()
        child.environment = ["PATH": "/usr/bin:/bin", "HOME": files.homeDirectoryForCurrentUser.path,
                             "TMPDIR": files.temporaryDirectory.path, "LANG": "en_US.UTF-8",
                             "OPENBLAS_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"]
        return child
    }

    static func selfTest(_ input: URL, _ output: URL, exact: Bool) throws {
        let process = try job(input: input, output: output, zh: false, exact: exact)
        let pipe = Pipe()
        process.standardOutput = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let result = try JSONDecoder().decode(Summary.self, from: data)
        guard process.terminationStatus == 0, files.fileExists(atPath: result.report),
              result.version == Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
        else { throw CocoaError(.fileReadCorruptFile) }
        print(String(decoding: data, as: UTF8.self))
    }
}

@MainActor
final class Scanner: ObservableObject {
    @Published var folder: URL?
    @Published var result: Summary?
    @Published var progress = ""
    @Published var warning = ""
    @Published var busy = false
    @Published var exact = false { didSet { result = nil; warning = "" } }
    @Published var target = false
    @Published var zh = (UserDefaults.standard.object(forKey: "ChineseReports") as? Bool)
        ?? (Locale.preferredLanguages.first?.hasPrefix("zh") == true) {
        didSet { UserDefaults.standard.set(zh, forKey: "ChineseReports") }
    }
    private var task: Process?
    private var cancelled = false

    func t(_ cn: String, _ en: String) -> String { zh ? cn : en }

    func choose() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = t("选择数据集", "Choose dataset")
        if panel.runModal() == .OK, let url = panel.url { select(url) }
    }

    func select(_ url: URL) {
        guard !busy else { return }
        result = nil
        let splits = ["train", "val", "test"].filter { name in
            let props = try? url.appendingPathComponent(name)
                .resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            return props?.isDirectory == true && props?.isSymbolicLink != true
        }
        guard url.isFileURL, splits.count > 1 else {
            folder = nil
            warning = t("请选择包含 train、val、test 中至少两个子目录的上级文件夹。",
                        "Choose the parent folder of at least two splits named train, val or test.")
            return
        }
        warning = ""
        folder = url
    }

    func scan() {
        guard let folder, !busy else { return }
        warning = ""
        result = nil
        cancelled = false
        let stamp = DateFormatter()
        stamp.locale = Locale(identifier: "en_US_POSIX")
        stamp.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let output = ScanTask.reports.appendingPathComponent(stamp.string(from: Date()) + " " + UUID().uuidString.prefix(8))
        do {
            try ScanTask.files.createDirectory(at: ScanTask.reports, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
            let child = try ScanTask.job(input: folder, output: output, zh: zh, exact: exact)
            let out = Pipe(), err = Pipe()
            child.standardOutput = out
            child.standardError = err
            let reader = err.fileHandleForReading
            reader.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                if data.isEmpty { handle.readabilityHandler = nil; return }
                let line = String(decoding: data, as: UTF8.self).split(separator: "\n").last.map(String.init) ?? ""
                DispatchQueue.main.async {
                    guard let self, self.task === child else { return }
                    self.progress = self.zh ? line
                        .replacingOccurrences(of: "Reading images", with: "读取图片")
                        .replacingOccurrences(of: "Comparing across splits", with: "跨集合比较")
                        .replacingOccurrences(of: "Writing report", with: "正在生成报告") : line
                }
            }
            child.terminationHandler = { [weak self] proc in
                let data = out.fileHandleForReading.readDataToEndOfFile()
                DispatchQueue.main.async {
                    guard let self, self.task === proc else { return }
                    self.busy = false
                    self.task = nil
                    if self.cancelled {
                        self.warning = self.t("扫描已取消。", "Scan cancelled.")
                    } else if proc.terminationStatus == 0,
                              let result = try? JSONDecoder().decode(Summary.self, from: data) {
                        self.result = result
                    } else {
                        self.warning = self.t("扫描未完成，请检查文件权限和图片数量。", "Scan failed. Check permissions and image counts.") + "\n" + self.progress
                    }
                }
            }
            try child.run()
            task = child
            busy = true
            progress = t("正在启动本机引擎，首次运行可能需要一分钟。", "Starting the local engine. First launch may take a minute.")
        } catch { warning = error.localizedDescription }
    }

    func cancel() {
        cancelled = true
        if task?.isRunning == true { task?.terminate() }
    }

    func showReports() {
        do {
            try ScanTask.files.createDirectory(at: ScanTask.reports, withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
            NSWorkspace.shared.open(ScanTask.reports)
        } catch { warning = error.localizedDescription }
    }
}

struct Dashboard: View {
    @ObservedObject var model: Scanner
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack {
                Image(systemName: "square.on.square").font(.title).foregroundStyle(.teal)
                Text("DataLeak AI").font(.title2.bold())
                Spacer()
                Button(model.zh ? "English" : "中文") { model.zh.toggle() }
                    .disabled(model.busy)
            }
            Divider()
            Text(model.t("检查跨集合重复图片", "Check for copies across splits")).font(.title.bold())
            Picker(model.t("检测模式", "Mode"), selection: $model.exact) {
                Text(model.t("基础查重", "Classic")).tag(false)
                Text(model.t("仅完全相同", "Identical files only")).tag(true)
            }.pickerStyle(.segmented).disabled(model.busy)
            Text(model.exact ?
                 model.t("仅比较文件内容，最多 100,000 张。重新编码、缩放或裁剪的副本将被跳过。",
                         "Compare file bytes across up to 100,000 images. Re-encoded, resized or cropped copies are outside this mode.") :
                 model.t("检查完全相同、镜像、轻微旋转和近似副本。最多 10,000 张图片。",
                         "Check identical, mirrored, slightly rotated and similar images. Up to 10,000 images."))
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Button(action: model.choose) {
                VStack(spacing: 9) {
                    Image(systemName: model.folder == nil ? "folder.badge.plus" : "folder.fill")
                        .font(.system(size: 32)).foregroundStyle(.teal)
                    Text(model.folder?.lastPathComponent ?? model.t("选择或拖入数据集文件夹", "Choose or drop a dataset folder"))
                        .font(.headline).lineLimit(1)
                    Text(model.folder?.path ?? model.t("包含 train、val、test 中至少两个子目录", "Include at least two of train, val and test"))
                        .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                .padding(18).frame(maxWidth: .infinity)
                .background(Color.teal.opacity(model.target ? 0.18 : 0.06))
                .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.teal.opacity(0.6),
                        style: StrokeStyle(lineWidth: 1.5, dash: [6,4])))
                .contentShape(Rectangle())
            }.buttonStyle(.plain).disabled(model.busy)
            .dropDestination(for: URL.self) { urls, _ in
                guard urls.count == 1, let url = urls.first, !model.busy else { return false }
                model.select(url)
                return true
            } isTargeted: { model.target = $0 }
            if model.busy {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(model.progress).lineLimit(2)
                    Spacer()
                    Button(model.t("取消", "Cancel"), action: model.cancel)
                }
            } else if let data = model.result {
                HStack {
                    metric(model.t("已扫描", "Scanned"), data.images)
                    metric(model.t("完全相同", "Identical"), data.exact)
                    metric(model.t("待复核", "Pending"), data.pending)
                    metric(model.t("已跳过", "Skipped"), data.skipped)
                }
                if data.skipped > 0 {
                    Text(model.t("部分图片未能读取，请查看报告。", "Some files could not be read. See the report.")).foregroundStyle(.orange)
                }
            } else if !model.warning.isEmpty {
                Text(model.warning).foregroundStyle(.orange).lineLimit(3).textSelection(.enabled)
            }
            Spacer(minLength: 0)
            HStack {
                Button(model.t("报告文件夹", "Reports folder"), action: model.showReports)
                Spacer()
                if let data = model.result {
                    Button(model.t("重新扫描", "Scan again"), action: model.scan)
                    Button(model.t("打开报告", "Open report")) {
                        let url = URL(fileURLWithPath: data.report)
                        if !ScanTask.files.fileExists(atPath: url.path) || !NSWorkspace.shared.open(url) {
                            model.result = nil
                            model.warning = model.t("未能打开报告，请重新扫描。", "Could not open the report. Scan again.")
                        }
                    }.keyboardShortcut(.defaultAction)
                } else {
                    Button(model.t("开始扫描", "Start scan"), action: model.scan)
                        .keyboardShortcut(.defaultAction).disabled(model.folder == nil || model.busy)
                }
            }.controlSize(.large)
            Label(model.t("本机离线处理。原图只读，报告含文件名和缩略图。", "Offline and read-only. Reports contain filenames and thumbnails."), systemImage: "lock")
                .font(.footnote).foregroundStyle(.secondary)
        }
        .tint(.teal).padding(28)
        .frame(minWidth: 590, idealWidth: 646, maxWidth: 860, minHeight: 570, idealHeight: 602)
        .onDisappear { model.cancel() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in model.cancel() }
    }

    func metric(_ label: String, _ number: Int) -> some View {
        VStack(alignment: .leading) {
            Text(String(number)).font(.title2.bold()).monospacedDigit()
            Text(label).foregroundStyle(.secondary)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct DataLeakDesktop: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var scanner = Scanner()
    init() {
        let args = CommandLine.arguments
        if args.count == 4 && ["--self-test", "--self-test-exact"].contains(args[1]) {
            do {
                try ScanTask.selfTest(URL(fileURLWithPath: args[2]), URL(fileURLWithPath: args[3]), exact: args[1] == "--self-test-exact")
                exit(0)
            } catch {
                print(error.localizedDescription)
                exit(1)
            }
        }
    }
    var body: some Scene {
        Window("DataLeak AI", id: "scan") { Dashboard(model: scanner) }
            .windowResizability(.contentSize)
    }
}
