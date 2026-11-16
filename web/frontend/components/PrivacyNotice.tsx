"use client";
import { useEffect, useId, useRef, useState } from "react";

// Nội dung đã duyệt (spec-web-privacy-notice.md), giữ nguyên từng ký tự; giao diện và test cùng dùng các hằng này.
export const privacyNoticeTitle = "Privacy notice";
export const privacyNoticeBody = "Your .eml file is sent to the analysis server only. It is processed in memory to produce the result and then discarded: emails are not saved, logged or shared. Links, images and attachments in the email are never opened or run. Do not upload emails you are not permitted to share.";
export const privacyNoticeCheckbox = "I understand";
export const privacyNoticeContinue = "Continue";

// Hộp thoại chặn toàn trang: không có nút đóng, Escape không đóng, focus chỉ xoay vòng trong hộp thoại.
// Việc xác nhận không được ghi nhớ: không dùng localStorage, sessionStorage hay cookie.
export default function PrivacyNotice({ onContinue }: { onContinue: () => void }) {
  const [understood, setUnderstood] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);
  const checkbox = useRef<HTMLInputElement>(null);
  const titleId = useId(), bodyId = useId();
  useEffect(() => {
    checkbox.current?.focus();
    // Tab/Shift+Tab luôn do hộp thoại xử lý, kể cả khi focus đang ở body, nên không thể rời hộp thoại.
    function contain(event: KeyboardEvent) {
      if (event.key !== "Tab" || !dialog.current) return;
      const controls = Array.from(dialog.current.querySelectorAll<HTMLElement>("input:not(:disabled), button:not(:disabled)"));
      if (!controls.length) return;
      event.preventDefault();
      const index = controls.indexOf(document.activeElement as HTMLElement);
      const step = event.shiftKey ? -1 : 1;
      const next = index === -1 ? (event.shiftKey ? controls.length - 1 : 0) : (index + step + controls.length) % controls.length;
      controls[next].focus();
    }
    document.addEventListener("keydown", contain);
    return () => document.removeEventListener("keydown", contain);
  }, []);
  return <div className="privacy-backdrop" onMouseDown={event => { if (!(event.target as Element).closest("input, button, label")) event.preventDefault(); }}>
    <div ref={dialog} className="privacy-dialog" role="dialog" aria-modal="true" aria-labelledby={titleId} aria-describedby={bodyId}>
      <h2 id={titleId}>{privacyNoticeTitle}</h2>
      <p id={bodyId}>{privacyNoticeBody}</p>
      <label className="privacy-check"><input ref={checkbox} type="checkbox" autoComplete="off" checked={understood} onChange={event => setUnderstood(event.target.checked)} />{privacyNoticeCheckbox}</label>
      <button type="button" className="button button-primary privacy-continue" disabled={!understood} onClick={onContinue}>{privacyNoticeContinue}</button>
    </div>
  </div>;
}
