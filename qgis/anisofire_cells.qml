<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0-Prizren" styleCategories="Symbology">
  <renderer-v2 type="graduatedSymbol" attr="prob" symbollevels="0" enabled="1" forceraster="0" graduatedMethod="GraduatedColor">
    <ranges>
      <range lower="0.000000000000000" upper="0.100000000000000" render="true" symbol="0" label="0.00 - 0.10"/>
      <range lower="0.100000000000000" upper="0.250000000000000" render="true" symbol="1" label="0.10 - 0.25"/>
      <range lower="0.250000000000000" upper="0.500000000000000" render="true" symbol="2" label="0.25 - 0.50"/>
      <range lower="0.500000000000000" upper="0.750000000000000" render="true" symbol="3" label="0.50 - 0.75"/>
      <range lower="0.750000000000000" upper="1.000000000000000" render="true" symbol="4" label="0.75 - 1.00"/>
    </ranges>
    <symbols>
      <symbol type="fill" name="0" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="255,255,212,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="80,80,80,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="1" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="254,217,142,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="80,80,80,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="2" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="254,153,41,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="80,80,80,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="3" alpha="0.90" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="217,72,1,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="80,80,80,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="4" alpha="0.95" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="153,0,0,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="80,80,80,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
