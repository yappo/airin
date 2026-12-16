import AppKit
import SwiftUI

/// The editable string can differ from the SwiftUI binding throughout IME composition.
/// Draw the placeholder in the same view that owns the marked range.
final class DraftTextView: NSTextView {
    var placeholder = "" { didSet { if oldValue != placeholder { needsDisplay = true } } }
    var showsPlaceholder: Bool { string.isEmpty && !hasMarkedText() }
    var commit: ((String) -> Void)?
    var focus: ((Bool) -> Void)?
    var composingChanged: ((Bool) -> Void)?
    private var composing = false
    private let edits = UndoManager()
    override var undoManager: UndoManager? { edits }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard showsPlaceholder else { return }
        let pad = textContainer?.lineFragmentPadding ?? 5
        let bounds = bounds.insetBy(dx: pad + textContainerInset.width, dy: textContainerInset.height)
        (placeholder as NSString).draw(in: bounds, withAttributes: [
            .font: font ?? NSFont.systemFont(ofSize: 15), .foregroundColor: NSColor.placeholderTextColor
        ])
    }

    override func setMarkedText(_ string: Any, selectedRange: NSRange, replacementRange: NSRange) {
        composing = true
        super.setMarkedText(string, selectedRange: selectedRange, replacementRange: replacementRange)
        composing = false
        composingChanged?(hasMarkedText())
        needsDisplay = true
    }

    override func unmarkText() {
        super.unmarkText()
        needsDisplay = true
        if !composing {
            composingChanged?(false)
            commit?(string)
        }
    }

    override func didChangeText() {
        super.didChangeText()
        needsDisplay = true
        if !composing && !hasMarkedText() {
            composingChanged?(false)
            commit?(string)
        }
    }

    override func becomeFirstResponder() -> Bool {
        guard super.becomeFirstResponder() else { return false }
        focus?(true)
        return true
    }

    override func resignFirstResponder() -> Bool {
        guard super.resignFirstResponder() else { return false }
        focus?(false)
        return true
    }
}

struct DraftEditor: NSViewRepresentable {
    let page: SessionPage
    let placeholder: String
    let label: String
    var focused: FocusState<Bool>.Binding

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.borderType = .noBorder
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        let editor = DraftTextView(frame: .zero)
        editor.font = .systemFont(ofSize: 15)
        editor.textColor = .labelColor
        editor.drawsBackground = false
        editor.isRichText = false
        editor.importsGraphics = false
        editor.allowsUndo = true
        editor.isAutomaticQuoteSubstitutionEnabled = false
        editor.isAutomaticDashSubstitutionEnabled = false
        editor.isAutomaticTextReplacementEnabled = false
        editor.isHorizontallyResizable = false
        editor.isVerticallyResizable = true
        editor.autoresizingMask = [.width]
        editor.textContainer?.widthTracksTextView = true
        editor.textContainer?.containerSize = NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude)
        editor.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        editor.commit = { [weak page] value in
            if page?.draft != value { page?.draft = value }
        }
        editor.composingChanged = { [weak page] marked in
            if page?.inputComposing != marked { page?.inputComposing = marked }
        }
        editor.focus = { value in
            Task { @MainActor in focused.wrappedValue = value }
        }
        scroll.documentView = editor
        return scroll
    }

    static func dismantleNSView(_ scroll: NSScrollView, coordinator: ()) {
        guard let editor = scroll.documentView as? DraftTextView else { return }
        editor.focus = nil
        // Confirm marked text into the owning draft before the view goes
        // away. The next session has a different editor and undo manager.
        if editor.hasMarkedText() { editor.unmarkText() }
        editor.composingChanged?(false)
        editor.composingChanged = nil
        editor.commit = nil
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let editor = scroll.documentView as? DraftTextView else { return }
        editor.placeholder = placeholder
        editor.setAccessibilityLabel(label)
        editor.setAccessibilityHelp("Return for a new line, Command-Return to send")
        if !editor.hasMarkedText(), editor.string != page.draft {
            editor.string = page.draft
            editor.setSelectedRange(NSRange(location: editor.string.utf16.count, length: 0))
            editor.undoManager?.removeAllActions()
            editor.needsDisplay = true
        }
        if focused.wrappedValue, let window = editor.window, window.firstResponder !== editor {
            DispatchQueue.main.async { [weak editor] in
                if let editor, focused.wrappedValue { editor.window?.makeFirstResponder(editor) }
            }
        }
    }
}
