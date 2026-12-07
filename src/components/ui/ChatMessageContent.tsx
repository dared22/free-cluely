import React, { useState } from "react"
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter"
import { dracula } from "react-syntax-highlighter/dist/esm/styles/prism"

interface ChatMessageContentProps {
  text: string
  isUser?: boolean
}

type MessageSegment =
  | { type: "text"; content: string }
  | { type: "code"; language: string; content: string }

function parseMessageSegments(text: string): MessageSegment[] {
  const segments: MessageSegment[] = []
  const codeBlockRegex = /```([a-zA-Z0-9_+#.-]*)[ \t]*\r?\n([\s\S]*?)```/g
  let lastIndex = 0
  let match: RegExpExecArray | null

  while ((match = codeBlockRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      const before = text.slice(lastIndex, match.index)
      if (before.trim().length > 0) {
        segments.push({ type: "text", content: before.trim() })
      }
    }

    const language = (match[1] || "text").toLowerCase()
    const code = match[2].replace(/\r?\n$/, "")
    segments.push({ type: "code", language, content: code })
    lastIndex = codeBlockRegex.lastIndex
  }

  if (lastIndex < text.length) {
    const rest = text.slice(lastIndex)
    if (rest.trim().length > 0) {
      segments.push({ type: "text", content: rest.trim() })
    }
  }

  if (segments.length === 0) {
    segments.push({ type: "text", content: text })
  }

  return segments
}

function renderInlineFormatting(line: string, isUser: boolean): React.ReactNode[] {
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*)/g
  const parts: React.ReactNode[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null
  let key = 0

  while ((match = tokenRegex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      parts.push(line.slice(lastIndex, match.index))
    }

    const token = match[0]
    if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code
          key={key++}
          className={`px-1 py-0.5 rounded font-mono text-[11px] ${
            isUser
              ? "bg-black/30 text-gray-100"
              : "bg-gray-200/80 text-gray-900"
          }`}
        >
          {token.slice(1, -1)}
        </code>
      )
    } else if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(
        <strong key={key++} className="font-semibold">
          {token.slice(2, -2)}
        </strong>
      )
    }

    lastIndex = tokenRegex.lastIndex
  }

  if (lastIndex < line.length) {
    parts.push(line.slice(lastIndex))
  }

  return parts
}

const CodeBlock: React.FC<{ language: string; code: string }> = ({
  language,
  code
}) => {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch (err) {
      console.error("Failed to copy code:", err)
    }
  }

  return (
    <div className="my-2 rounded-lg overflow-hidden border border-gray-700/60 bg-[#282a36] shadow-sm">
      <div className="flex items-center justify-between px-2.5 py-1 bg-[#1e2029] text-[10px] text-gray-300 border-b border-gray-700/50">
        <span className="font-mono uppercase tracking-wider">{language}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="px-1.5 py-0.5 rounded bg-white/10 hover:bg-white/20 text-gray-200 transition-colors"
        >
          {copied ? "Copied!" : "Copy"}
        </button>
      </div>
      <div className="overflow-x-auto">
        <SyntaxHighlighter
          language={language}
          style={dracula}
          customStyle={{
            margin: 0,
            padding: "0.65rem 0.75rem",
            fontSize: "11px",
            lineHeight: "1.5",
            background: "transparent"
          }}
          codeTagProps={{
            style: {
              fontFamily:
                "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
            }
          }}
        >
          {code}
        </SyntaxHighlighter>
      </div>
    </div>
  )
}

const ChatMessageContent: React.FC<ChatMessageContentProps> = ({
  text,
  isUser = false
}) => {
  const segments = parseMessageSegments(text)

  return (
    <div className="space-y-1.5 select-text">
      {segments.map((segment, index) => {
        if (segment.type === "code") {
          return (
            <CodeBlock
              key={index}
              language={segment.language}
              code={segment.content}
            />
          )
        }

        const lines = segment.content.split(/\r?\n/)
        return (
          <div key={index} className="whitespace-pre-wrap break-words leading-relaxed">
            {lines.map((line, lineIdx) => (
              <React.Fragment key={lineIdx}>
                {renderInlineFormatting(line, isUser)}
                {lineIdx < lines.length - 1 && "\n"}
              </React.Fragment>
            ))}
          </div>
        )
      })}
    </div>
  )
}

export default ChatMessageContent
