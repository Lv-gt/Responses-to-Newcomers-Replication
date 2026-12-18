$ErrorActionPreference='Stop'
[Console]::InputEncoding=[Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$null=ConvertFrom-Markdown -InputObject '> initialize'
function Get-Quotes($block) {
    if ($block -is [Markdig.Syntax.QuoteBlock]) { $block.Span; return }
    if ($block -is [Markdig.Syntax.ContainerBlock]) {
        foreach ($child in $block) { Get-Quotes $child }
    }
}
while ($null -ne ($line=[Console]::ReadLine())) {
    $texts=ConvertFrom-Json -InputObject $line
    $clean=foreach ($s in $texts) {
        $v=$s
        $doc=[Markdig.Markdown]::Parse($s)
        foreach ($span in (Get-Quotes $doc | Sort-Object Start -Descending)) {
            $len=$span.End-$span.Start+1
            $block=$s.Substring($span.Start,$len)
            if ($block -match '^\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]') {
                $replacement=$block -replace '(?m)^[ ]{0,3}>[ ]?',''
            } else {
                $replacement=$block -replace '(?m)^[ ]{0,3}>[^\r\n]*(\r?\n|$)',''
            }
            $v=$v.Remove($span.Start,$len).Insert($span.Start,$replacement)
        }
        $v.Trim()
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject @($clean) -Compress -Depth 5))
}
