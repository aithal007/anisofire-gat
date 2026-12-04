<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0-Prizren" styleCategories="Symbology">
  <renderer-v2 type="graduatedSymbol" attr="residual" symbollevels="0" enabled="1" forceraster="0" graduatedMethod="GraduatedColor">
    <ranges>
      <range lower="-1.000000000000000" upper="-0.500000000000000" render="true" symbol="0" label="-1.0 - -0.5 (over-predicted)"/>
      <range lower="-0.500000000000000" upper="-0.100000000000000" render="true" symbol="1" label="-0.5 - -0.1"/>
      <range lower="-0.100000000000000" upper="0.100000000000000" render="true" symbol="2" label="-0.1 - 0.1"/>
      <range lower="0.100000000000000" upper="0.500000000000000" render="true" symbol="3" label="0.1 - 0.5"/>
      <range lower="0.500000000000000" upper="1.000000000000000" render="true" symbol="4" label="0.5 - 1.0 (under-predicted)"/>
    </ranges>
    <symbols>
      <symbol type="fill" name="0" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="5,48,97,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="60,60,60,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="1" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="146,197,222,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="60,60,60,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="2" alpha="0.60" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="247,247,247,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="60,60,60,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="3" alpha="0.85" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="244,165,130,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="60,60,60,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
      <symbol type="fill" name="4" alpha="0.90" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" pass="0" enabled="1" locked="0">
          <Option type="Map">
            <Option name="color" type="QString" value="178,24,43,255"/>
            <Option name="style" type="QString" value="solid"/>
            <Option name="outline_color" type="QString" value="60,60,60,80"/>
            <Option name="outline_width" type="QString" value="0.10"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
