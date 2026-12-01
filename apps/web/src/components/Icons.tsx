import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement> & { size?: number };

function BaseIcon({ size = 16, children, ...rest }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  );
}

export function IconOverview(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="2.5" y="2.5" width="6" height="6" rx="1.2" />
      <rect x="11.5" y="2.5" width="6" height="6" rx="1.2" />
      <rect x="2.5" y="11.5" width="6" height="6" rx="1.2" />
      <rect x="11.5" y="11.5" width="6" height="6" rx="1.2" />
    </BaseIcon>
  );
}

export function IconWorkflow(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <circle cx="4.5" cy="5.5" r="2" />
      <circle cx="15.5" cy="5.5" r="2" />
      <circle cx="10" cy="14.5" r="2" />
      <path d="M6.5 5.5h7M5.5 7.3l3.3 5.5M14.5 7.3l-3.3 5.5" />
    </BaseIcon>
  );
}

export function IconDocument(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M5 2.5h6.5L15.5 6.5v11a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-14a1 1 0 0 1 1-1Z" />
      <path d="M11.5 2.5v4h4M7 10h6M7 13.5h4.5" />
    </BaseIcon>
  );
}

export function IconVision(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M2 10s3.2-5 8-5 8 5 8 5-3.2 5-8 5-8-5-8-5Z" />
      <circle cx="10" cy="10" r="2.3" />
    </BaseIcon>
  );
}

export function IconCode(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="m7 6.5-3.5 3.5L7 13.5M13 6.5l3.5 3.5-3.5 3.5M11.2 4.5l-2.4 11" />
    </BaseIcon>
  );
}

export function IconReasoning(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M10 3v14M4 6.5h12M5.5 13.5h9" />
      <circle cx="4" cy="6.5" r="1.3" fill="currentColor" stroke="none" />
      <circle cx="16" cy="6.5" r="1.3" fill="currentColor" stroke="none" />
      <circle cx="5.5" cy="13.5" r="1.3" fill="currentColor" stroke="none" />
      <circle cx="14.5" cy="13.5" r="1.3" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}

export function IconModels(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="3" y="3.5" width="14" height="4.2" rx="1.2" />
      <rect x="3" y="12.3" width="14" height="4.2" rx="1.2" />
      <path d="M6 5.6h.01M6 14.4h.01M9.5 5.6h4.5M9.5 14.4h4.5M10 7.7v4.6" />
    </BaseIcon>
  );
}

export function IconAudit(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M10 2.5 16.5 5v4.7c0 3.7-2.6 6.5-6.5 7.8-3.9-1.3-6.5-4.1-6.5-7.8V5L10 2.5Z" />
      <path d="m7.3 10.2 1.9 1.9 3.6-3.8" />
    </BaseIcon>
  );
}

export function IconSettings(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <circle cx="10" cy="10" r="2.6" />
      <path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M15.3 4.7l-1.4 1.4M6.1 13.9l-1.4 1.4" />
    </BaseIcon>
  );
}

export function IconSun(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <circle cx="10" cy="10" r="3.2" />
      <path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M15.3 4.7l-1.4 1.4M6.1 13.9l-1.4 1.4" />
    </BaseIcon>
  );
}

export function IconMoon(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M15.8 11.7A6.2 6.2 0 0 1 8.3 4.2a6.2 6.2 0 1 0 7.5 7.5Z" />
    </BaseIcon>
  );
}

export function IconMonitor(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="2.5" y="3.5" width="15" height="10" rx="1.4" />
      <path d="M7 16.5h6M10 13.5v3" />
    </BaseIcon>
  );
}

export function IconUpload(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M10 13.5V4M6.5 7.5 10 4l3.5 3.5M3.5 13.5v2a1 1 0 0 0 1 1h11a1 1 0 0 0 1-1v-2" />
    </BaseIcon>
  );
}

export function IconPlay(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M6.5 4.5 15.5 10l-9 5.5v-11Z" />
    </BaseIcon>
  );
}

export function IconCheck(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="m4.5 10.2 3.5 3.6 7.5-7.6" />
    </BaseIcon>
  );
}

export function IconAlert(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M10 3 17.5 16.2H2.5L10 3Z" />
      <path d="M10 8v3.6M10 14h.01" />
    </BaseIcon>
  );
}

export function IconClose(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="m5 5 10 10M15 5 5 15" />
    </BaseIcon>
  );
}

export function IconCopy(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="7" y="7" width="9.5" height="9.5" rx="1.2" />
      <path d="M4.5 13H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h8a1 1 0 0 1 1 1v.5" />
    </BaseIcon>
  );
}

export function IconArrowRight(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M4 10h12M11.5 5.5 16 10l-4.5 4.5" />
    </BaseIcon>
  );
}

export function IconRefresh(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M16 10a6 6 0 1 1-1.5-4M16 3.5V7h-3.5" />
    </BaseIcon>
  );
}

export function IconTrash(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M4 5.5h12M8 5.5V4a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1.5M5.5 5.5l.8 10.5a1 1 0 0 0 1 .9h5.4a1 1 0 0 0 1-.9l.8-10.5" />
    </BaseIcon>
  );
}

export function IconActivity(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M2.5 10h3.2l2.1-5.2 4.1 10.4L14 10h3.5" />
    </BaseIcon>
  );
}

export function IconLock(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="4.5" y="9" width="11" height="8" rx="1.4" />
      <path d="M7 9V6.5a3 3 0 0 1 6 0V9" />
    </BaseIcon>
  );
}

export function IconMenu(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M3.5 5.5h13M3.5 10h13M3.5 14.5h13" />
    </BaseIcon>
  );
}

export function IconPanelRight(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="2.5" y="3.5" width="15" height="13" rx="1.5" />
      <path d="M12.5 3.5v13" />
    </BaseIcon>
  );
}

export function IconDownload(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <path d="M10 3.5V13M6.5 9.5 10 13l3.5-3.5M3.5 14v1.5a1 1 0 0 0 1 1h11a1 1 0 0 0 1-1V14" />
    </BaseIcon>
  );
}

export function IconTerminal(props: IconProps) {
  return (
    <BaseIcon {...props}>
      <rect x="2.5" y="3.5" width="15" height="13" rx="1.5" />
      <path d="m6 8 2.5 2L6 12M10.5 12h3.5" />
    </BaseIcon>
  );
}
