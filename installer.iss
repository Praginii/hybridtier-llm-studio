; HybridTier LLM Studio — Inno Setup 6 Windows Installer Script
#define MyAppName "HybridTier LLM Studio"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "Praginii (Open Source)"
#define MyAppURL "https://github.com/Praginii/hybridtier-llm-studio"
#define MyAppExeName "HybridTier_LLM.exe"

[Setup]
AppId={{8C3A7E42-5D91-4B6A-9F2E-7142C9A80311}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}/releases
; Install under LocalAppData so models/ and data/ are always writable without Admin UAC issues
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
LicenseFile=LICENSE
OutputDir=installer_out
OutputBaseFilename=HybridTier_LLM_Studio_Setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#MyAppExeName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Dirs]
Name: "{app}\models"
Name: "{app}\data"
Name: "{app}\engines"

[Files]
Source: "dist\HybridTier_LLM\*"; DestDir: "{app}"; Excludes: "data\*,models\*,engines\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
