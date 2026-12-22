function varargout = kvlSetMeshCollectionPositions( varargin )
%
%

numberOfOutputs = 0;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'SetMeshCollectionPositions', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
